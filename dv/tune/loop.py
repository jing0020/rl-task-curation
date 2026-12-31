"""The tuning loop: measure, label failures, make one edit, check it, measure again.

Everything is kept in the run folder and nothing is done twice, so a run that stopped (a crash, or
an author that has not answered yet) continues when it is started again:

    run/v0/task/            the task as given
    run/v1/plan.json        parent version, edit type and size
    run/v1/ask-edit-0/      the request to the author, the variants it wrote (task-1/, task-2/, ...),
                            the checks on each, and its answer
    run/v1/screen/          a few rollouts of each variant, which decide the one that becomes v1
    run/v1/task/            that variant
    run/v1/jobs/            Harbor jobs with all trajectories
    run/v1/ask-label-0/     the labelling request and its answer
    run/report.json, report.md
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from ..budget import decide
from . import label as L
from . import policy as P
from . import task as T
from .author import AuthorFailed, BadAnswer


@dataclass
class Config:
    lo: float = 0.25
    hi: float = 0.75
    target: float | None = None     # where edits aim; the middle of the band if not set
    batch: int = 8                  # rollouts between two looks at the stopping rule; 4 costs a little less, waits more
    max_n: int = 32                 # most rollouts to judge one version
    confirm_n: int = 32             # fresh rollouts before a version is accepted
    max_versions: int = 6
    variants: int = 3               # versions of different strength the author writes per round (1 to 4)
    screen_n: int = 4               # rollouts to choose between them; not counted afterwards
    label_limit: int = 8            # failures the author reads per version
    tries: int = 3                  # how often the author may correct an unusable answer
    hardening: str = "problem"      # "problem" changes what has to be worked out, "rule" adds rules to follow
    notice_max: float = 0.5         # GUESS: a hardened task is refused if restating its rules removes more of its failures

    @property
    def aim(self) -> float:
        return self.target if self.target is not None else (self.lo + self.hi) / 2


class Stuck(Exception):
    """The loop cannot go on without a person."""


class Declined(Exception):
    """The author says that this kind of edit does not suit the task."""


PROBLEM_TIPS = """
The task must become harder to solve, not easier to misread:

- State the changed behaviour early, as an instruction in a sentence of its own, and show it in an example. Correct every
  sentence and example that no longer holds. A solver that fails should have understood what is asked.
- Change what the main computation has to do. Input checks, special cases for None or empty input, rounding, output
  formats and extra exceptions are refused, because they only test whether the solver notices them.
- The result must still be one sensible problem, not two glued together.
- Set the strength by what this solver can do, not by what looks hard to you. `experience.md`, if present, lists what such edits did on
  other tasks. Look for what separates the ones that landed in the band from the others. Without it, make the three
  versions differ widely, because solvers differ in what they find hard.
- `tried.md`, if present, has every variant tried so far on this task, how often it passed, and one failed answer.
- `evidence/passed-*.md` shows how the solver solves the present version, if it does.
"""

# For hardening="rule".
STRENGTH_TIPS = """
How to set the strength of a new rule:

- Where the rule stands matters as much as what it says. Stated up front, repeated where the return value is
  described and shown in an example, it is milder. Stated once at the end, it is stronger.
- `experience.md`, if present, lists what such edits did on other tasks. Size yours by it.
- Writing the same rule at different places is a good way to get versions of different strength.
"""

EDIT_REQUEST = """# Edit this RL coding task

The task is in {folders} (Harbor format). The model `{solver}` passes it in {k} of {n} attempts ({p:.0%}).
We want a pass rate near {aim:.0%}; anything from {lo:.0%} to {hi:.0%} is accepted.

## The edit: `{edit}`

{what}

{amount}{defect}
You may change only: {allowed}. Edit the files in place.

## Rules

- Make only this type of edit. The loop measures what each type does.
- The tests may only check what `instruction.md` states or clearly implies. Never make the task harder by
  being vague or by testing something unstated.
- Never put the solution, or code that is most of it, in `instruction.md`.
- `solution/` must pass the tests, and doing nothing must fail them.{extra}

## Evidence

- `evidence/summary.md`: failures per test. `evidence/<attempt>.md`: failed attempts of this version.
- `history.md`: every version so far, its edit and its pass rate.{bracket}

When the edit is done, write `answer.json`:

```json
{{"variants": [{{"summary": "<one sentence: what you changed>", "predicted_pass_rate": <number from 0 to 1>{reminder}}}{more}]}}
```
{about_reminder}"""

REMINDER = ''', "reminder": "<see below>"'''
ABOUT_REMINDER = """
`reminder` restates bluntly, in one to three sentences, everything your version asks for that the original task did not, for example
"Important: only subsequences of even length count." Do not say how to do it.{before}
The loop adds it to a copy of an accepted task and measures again: if most failures disappear, the solver had only overlooked
the change, and the task is refused.
"""
MAY_DECLINE = """
If this kind of edit does not suit the task, for example because no clearly faster algorithm exists, do not bend it into
something else. Write `{"cannot": "<why>"}` as the answer, and the loop picks another kind.
"""


class Loop:
    def __init__(self, task: Path, run: Path, runner, author, cfg: Config, log: Path | None = None, say=print,
                 learn_from: list[Path] = ()):
        self.run_dir, self.runner, self.author, self.cfg, self.say = run, runner, author, cfg, say
        self.log, self.learn_from = log or run / "effects.jsonl", list(learn_from)
        self.versions: list[dict] = []
        self.fresh = 0
        if not (run / "v0" / "task").exists():
            if T.missing(task):
                raise Stuck(f"{task} is not a complete Harbor task; missing: {', '.join(T.missing(task))}")
            T.copy(task, run / "v0" / "task")

    # ---- small helpers ----------------------------------------------------------------------

    def dir(self, i: int) -> Path:
        return self.run_dir / f"v{i}"

    def _ask(self, prepare, check):
        """Ask the author; send unusable answers back with the reason, at most cfg.tries times."""
        problem = ""
        for t in range(self.cfg.tries):
            folder = prepare(t, problem)
            try:
                answer = self.author.ask(folder)
                check(answer, folder)
                return answer, folder
            except AuthorFailed as e:
                raise Stuck(str(e)) from None
            except BadAnswer as e:
                problem = str(e)
                self.say(f"  author's answer refused: {problem}")
        raise Stuck(f"no usable answer from the author after {self.cfg.tries} tries; last problem: {problem}")

    @staticmethod
    def _retry_note(folder: Path, problem: str) -> None:
        f = folder / "REQUEST.md"
        if problem and "## Your last answer was refused" not in f.read_text():
            f.write_text(f.read_text() + f"\n## Your last answer was refused\n\n{problem}\n\n"
                         "Task folders, if any, hold your last attempt. Correct it.\n")

    # ---- measuring --------------------------------------------------------------------------

    def _count(self, attempts: list[dict]) -> tuple[int, int]:
        valid = [a["passed"] for a in attempts if a["passed"] is not None]
        return sum(valid), len(valid)

    def measure(self, i: int) -> dict:
        c, d = self.cfg, self.dir(i)
        rule = lambda a: decide(*self._count(a), c.lo, c.hi, max_n=c.max_n)  # noqa: E731
        # After a tests-only edit the old answers still count as answers to this task. Grade them first,
        # and buy new rollouts only if the task could be in range.
        plan = json.loads((d / "plan.json").read_text()) if i else None
        if plan and self.versions[plan["parent"]]["by"] == "rollouts" and \
                T.only_grading_changed(self.dir(plan["parent"]) / "task", d / "task"):
            old = [j for j in sorted((self.dir(plan["parent"]) / "jobs").glob("m*")) if j.is_dir()]
            attempts = [a for j in old for a in self.runner.regrade(d / "task", j, d / "jobs" / f"regrade-{j.name}")]
            if rule(attempts) in ("below", "above"):
                return self._measured(attempts, rule(attempts), "regrade")
        attempts, b, empty = [], 0, 0
        while (verdict := rule(attempts)) == "more":
            got = self.runner.rollouts(d / "task", c.batch, d / "jobs" / f"m{b:02d}")
            attempts += got
            self.fresh += len(got)
            b, empty = b + 1, 0 if self._count(got)[1] else empty + 1
            if empty == 2:
                raise Stuck(f"v{i}: two batches in a row gave no valid result. First error: {got[0]['error']}")
        return self._measured(attempts, verdict, "rollouts")

    def _measured(self, attempts, verdict, by) -> dict:
        k, n = self._count(attempts)
        return {"passes": k, "n": n, "near": round(L.near(attempts), 3), "broken": len(attempts) - n,
                "verdict": verdict, "by": by, "attempts": attempts}

    def confirm(self, i: int) -> dict:
        """The rollouts that stopped the loop look better than the task is, so acceptance uses new ones."""
        got = self.runner.rollouts(self.dir(i) / "task", self.cfg.confirm_n, self.dir(i) / "jobs" / "confirm")
        self.fresh += len(got)
        k, n = self._count(got)
        ok = n >= self.cfg.confirm_n / 2 and self.cfg.lo <= k / n <= self.cfg.hi
        return {"passes": k, "n": n, "ok": ok, "attempts": got}

    def _reminder(self, i: int) -> str:
        """The latest restatement of what version i asks beyond the original task. Each one covers all earlier edits."""
        v = self.versions[i]
        while not v["reminder"] and v["parent"] is not None:
            v = self.versions[v["parent"]]
        return (v["reminder"] or "").strip()

    def noticing(self, i: int, conf: dict) -> bool:
        """Whether a hardened version is hard only because the solver overlooks what is new.

        Measures a copy in which what is new is restated in bold. The share of failures that this removes
        is an estimate from two samples, so it can be off by about 0.2 with 32 rollouts each.
        """
        text = self._reminder(i)
        if not text:
            return False
        copy = self.dir(i) / "reminded"
        if not copy.exists():
            T.copy(self.dir(i) / "task", copy)
            T.add_reminder(copy, text)
        got = self.runner.rollouts(copy, self.cfg.confirm_n, self.dir(i) / "jobs" / "reminded")
        self.fresh += len(got)
        k, n = self._count(got)
        if n < self.cfg.confirm_n / 2:
            raise Stuck(f"v{i}: too few valid rollouts with the reminder")
        p, q = conf["passes"] / conf["n"], k / n
        gone = max(0.0, (q - p) / (1 - p)) if p < 1 else 0.0
        self.versions[i]["reminded"] = {"passes": k, "n": n, "failures_gone": round(gone, 2)}
        self.say(f"v{i}: {k}/{n} passed with the new rules restated, so that removes {gone:.0%} of the failures")
        return gone > self.cfg.notice_max

    # ---- labelling --------------------------------------------------------------------------

    def label(self, i: int, attempts: list[dict]) -> dict:
        names = [a["trial"] for a in L.pick_failures(attempts, self.cfg.label_limit)]
        if not names:
            return {"labels": {}, "defect": ""}

        def prepare(t, problem):
            f = self.dir(i) / f"ask-label-{t}"
            L.request(f, self.dir(i) / "task", self.runner.solver, attempts, self.cfg.label_limit)
            self._retry_note(f, problem)
            return f
        return self._ask(prepare, lambda a, f: L.check(a, f, names))[0]

    # ---- editing ----------------------------------------------------------------------------

    def plan(self, i: int) -> dict:
        f = self.dir(i) / "plan.json"
        if not f.exists():
            v, last, two = P.parent(self.versions, self.cfg.aim), self.versions[-1], None
            # The last round missed, but its variants lie on both sides of the band: try again between them.
            if last["i"] and last["verdict"] in ("below", "above") and not P.defect(last):
                two = P.straddle(last, self.cfg.lo, self.cfg.hi)
            if two:
                v = self.versions[last["parent"]]
            used = [w["edit"] for w in self.versions if w["parent"] == v["i"]] + self._declined(len(self.versions)) * 9
            log = self._read_log()
            own, others = ([r for r in log if (r["run"] == self.run_dir.name) == mine] for mine in (True, False))
            p = {"parent": v["i"], **P.choose(v, self.cfg.aim, others, own, used, last["edit"] if two else None,
                                             self.cfg.hardening)}
            if two:
                p["between"] = [{"task": f"v{last['i']}/{x['task']}", "summary": x["summary"]} for x in two]
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(p, indent=1))
        return json.loads(f.read_text())

    def _read_log(self) -> list[dict]:
        return P.read_log([self.log, *self.learn_from], self.runner.solver, self.author.name)

    def _declined(self, i: int) -> list[str]:
        return [d.name.partition("-declined-")[2] for d in sorted(self.run_dir.glob(f"v{i}-declined-*"))]

    @staticmethod
    def _defect_text(v: dict) -> str:
        if v.get("noticing"):
            return (f"solvers overlook what earlier edits added. {v['confirm']['passes']} of {v['confirm']['n']} attempts passed, and "
                    f"{v['reminded']['passes']} of {v['reminded']['n']} when it was restated at the end.")
        return v["defect"] or "most failed attempts ignore a rule that is stated; see the evidence."

    def edit(self, i: int, plan: dict) -> dict:
        """Get the variants written and checked, screen them, and make the most promising one version i."""
        v, c, kind = self.versions[plan["parent"]], self.cfg, plan["edit"]
        src, e, repair = self.dir(v["i"]) / "task", P.EDITS[kind], kind in P.REPAIRS.values()
        vs = P.variants(v, plan, c.variants)
        # After a simplification, the reminder of an earlier harder edit may no longer be true.
        old_reminder = self._reminder(v["i"])
        remind = kind in P.NEW_BEHAVIOUR or (kind == "cut_scope" and bool(old_reminder))
        may_decline = e.shift < 0 and "between" not in plan
        easy, hard = P.bracket([w for w in self.versions if not P.defect(w)], c.aim)

        def prepare(t, problem):
            f = self.dir(i) / f"ask-edit-{t}"
            if not f.exists():
                L.write_evidence(f, v["attempts"], L.pick_failures(v["attempts"], c.label_limit),
                                 2 if kind in P.NEW_BEHAVIOUR else 0)
                (f / "history.md").write_text(self.table())
                seen = "" if repair else P.experience([r for r in self._read_log() if r["run"] != self.run_dir.name],
                                                      P.HARDER[c.hardening] if e.shift < 0 else (kind,), c.lo, c.hi)
                if seen:
                    (f / "experience.md").write_text("# What such edits did on other tasks (passes before -> after)\n\n" + seen)
                tried = sorted(self.run_dir.glob("v*/screened.md"))
                if tried:
                    (f / "tried.md").write_text("\n\n".join(x.read_text() for x in tried))
                between = ""
                pair = None
                if "between" in plan:
                    pair = [(self.run_dir / x["task"], x["summary"]) for x in plan["between"]]
                elif easy and hard and not repair:
                    pair = [(self.dir(w["i"]) / "task", f"v{w['i']}, {w['passes']}/{w['n']} passed") for w in (easy, hard)]
                if pair:
                    (f / "bracket.md").write_text(
                        f"Too easy: {pair[0][1]}\nToo hard: {pair[1][1]}\n\nDifference, from the easy one to the hard one:\n\n"
                        "```diff\n" + T.diff(pair[0][0], pair[1][0]) + "\n```\n")
                    between = ("\n- `bracket.md`: one version that is too easy and one that is too hard. "
                               "Your edits should land between them.")
                amount = "" if repair else (
                    ("Write one version of the edit" if len(vs) == 1 else
                     f"Write {len(vs)} versions of the edit that differ in strength, one per folder. Each starts from the "
                     "same task") + ":\n\n" + "\n".join(f"- `task-{j + 1}/`: aim for about {x['target']:.0%} of attempts "
                                                       "passing" for j, x in enumerate(vs))
                    + "\n\n`history.md` shows what earlier edits were predicted to do and what they did. If they fell "
                      "short or\nwent too far, size these accordingly.\n"
                    + ((STRENGTH_TIPS if c.hardening == "rule" else PROBLEM_TIPS) if kind in P.NEW_BEHAVIOUR else ""))
                (f / "REQUEST.md").write_text(EDIT_REQUEST.format(
                    solver=self.runner.solver, k=v["passes"], n=v["n"], p=v["passes"] / max(v["n"], 1), aim=c.aim,
                    folders=", ".join(f"`task-{j + 1}/`" for j in range(len(vs))), more=", ..." if len(vs) > 1 else "",
                    reminder=REMINDER if remind else "",
                    about_reminder=(ABOUT_REMINDER.format(before=f'\nThe present version has "{old_reminder}" Keep what is still true.'
                                                          if old_reminder else "") if remind else "")
                    + (MAY_DECLINE if may_decline else ""),
                    lo=c.lo, hi=c.hi, edit=kind, what=e.what, amount=amount,
                    defect=f"Defect: {self._defect_text(v)}\n" if repair else "",
                    allowed=", ".join(f"`{x}`" for x in e.may_change), bracket=between,
                    extra="\n- The old reference solution must fail the new tests; otherwise the change is not tested."
                          if kind in P.NEW_BEHAVIOUR else ""))
                for j in range(len(vs)):
                    T.copy(src if not problem else self.dir(i) / f"ask-edit-{t - 1}" / f"task-{j + 1}", f / f"task-{j + 1}")
            self._retry_note(f, problem)
            return f

        def check(answer, folder):
            if answer.get("cannot") and may_decline:
                raise Declined(str(answer["cannot"]))
            said = answer.get("variants")
            if not isinstance(said, list) or len(said) != len(vs) or \
                    not all(isinstance(x, dict) and str(x.get("summary", "")).strip() for x in said):
                raise BadAnswer(f"answer.json needs `variants`: a list of {len(vs)}, each with a `summary`")
            if remind and not all(str(x.get("reminder", "")).strip() for x in said):
                raise BadAnswer("each variant needs a `reminder`")
            with ThreadPoolExecutor(len(vs)) as ex:
                bad = {j: x for j, x in enumerate(ex.map(lambda j: self._problem(folder, j, src, kind), range(len(vs)))) if x}
            # On the last try, go on with the variants that are fine.
            if bad and (len(bad) == len(vs) or folder.name != f"ask-edit-{c.tries - 1}"):
                raise BadAnswer("\n\n".join(f"task-{j + 1}: {x}" for j, x in bad.items()))
            answer["usable"] = [j for j in range(len(vs)) if j not in bad]

        answer, folder = self._ask(prepare, check)
        usable, screens, best = answer["usable"], {}, answer["usable"][0]
        if len(usable) > 1:
            with ThreadPoolExecutor(len(usable)) as ex:
                got = list(ex.map(lambda j: self.runner.rollouts(folder / f"task-{j + 1}", c.screen_n,
                                                                 self.dir(i) / "screen" / f"{j + 1}"), usable))
            for j, attempts in zip(usable, got):
                k, n = self._count(attempts)
                self.fresh += len(attempts)
                screens[j] = {"passes": k, "n": n, "near": round(L.near(attempts), 3)}
            (self.dir(i) / "screened.md").write_text(f"# v{i}, `{kind}` on v{v['i']}\n\n" + "\n\n".join(
                f"## {answer['variants'][j]['summary']}\n\n{screens[j]['passes']} of {screens[j]['n']} attempts passed.\n\n"
                + "".join(L.render(a, 2500).replace("\n#", "\n###") for a in L.pick_failures(attempts, 1))
                for j, attempts in zip(usable, got)))
            best = usable[P.pick(v, plan, [vs[j] for j in usable], [screens[j] for j in usable], c.aim)]
            self.say(f"v{i}: screened " + ", ".join(f"{s['passes']}/{s['n']}" for s in screens.values())
                     + f"; going on with variant {best + 1}")
        if not (self.dir(i) / "task").exists():
            T.copy(folder / f"task-{best + 1}", self.dir(i) / "task")
        rows = [{**vs[j], "summary": answer["variants"][j]["summary"], "screen": screens.get(j), "chosen": j == best,
                 "task": f"{folder.name}/task-{j + 1}", "reminder": answer["variants"][j].get("reminder") if remind else None,
                 "predicted": answer["variants"][j].get("predicted_pass_rate")} for j in usable]
        return {"variants": rows, **next(r for r in rows if r["chosen"])}

    def _problem(self, folder: Path, j: int, old: Path, kind: str) -> str | None:
        """What is wrong with variant j, or None. Cheap checks first, then real runs: the reference solution
        twice, an empty attempt once and, where the edit adds behaviour, the old reference."""
        new, allowed = folder / f"task-{j + 1}", P.EDITS[kind].may_change
        diff = T.changed(old, new)
        outside = [x for x in diff if not x.startswith(allowed)]
        if not diff:
            return "no file was changed"
        if outside:
            return f"a `{kind}` edit may not change {', '.join(outside)}"
        if T.missing(new):
            return f"these files are gone: {', '.join(T.missing(new))}"
        try:
            T.sync_expected_tests(new)
        except SyntaxError as x:
            return f"tests/test_solution.py does not parse: {x}"
        changes_problem = kind in P.HARDER["problem"] and kind in P.NEW_BEHAVIOUR
        if changes_problem and kind != "tighten_efficiency" and T.only_checks_added(old, new):
            return ("the new reference solution is the old one behind an input check or a special case. "
                    "Change what the main computation has to do")
        out, jobs = folder / f"checks-{j + 1}.json", folder / f"checks-{j + 1}"
        if not out.exists():
            runs = {"reference": (new, "oracle", 2), "nothing": (new, "nop", 1)}
            if kind in P.NEW_BEHAVIOUR:
                mixed = folder / f"old-reference-{j + 1}"
                shutil.rmtree(mixed, ignore_errors=True)
                T.copy(new, mixed)
                shutil.rmtree(mixed / "solution")
                T.copy(old / "solution", mixed / "solution")
                T.alias_renamed(mixed / "solution/solution.py", new / "solution/solution.py")
                runs["old reference"] = (mixed, "oracle", 1)

            def one(kv):
                got = self.runner.builtin(*kv[1], jobs / kv[0].replace(" ", "-"))
                if any(a["passed"] is None for a in got):       # most often Docker trouble, not the author's doing
                    got = self.runner.builtin(*kv[1], jobs / (kv[0].replace(" ", "-") + "-again"))
                return got
            with ThreadPoolExecutor(3) as ex:
                res = dict(zip(runs, ex.map(one, runs.items())))
            out.write_text(json.dumps({k: [{x: a[x] for x in ("passed", "error", "tests", "test_messages")} for a in r]
                                       for k, r in res.items()}, indent=1))
        res = json.loads(out.read_text())
        broken = [f"{k}: {a['error']}" for k, r in res.items() for a in r if a["passed"] is None]
        if broken or not all(res.values()):
            return "the task did not run: " + "; ".join(broken)
        if not all(a["passed"] for a in res["reference"]):
            return "the reference solution fails the tests:\n" + "\n".join(
                m for a in res["reference"] for m in a["test_messages"].values())[:2000]
        if any(a["passed"] for a in res["nothing"]):
            return "the tests pass when nothing is done"
        if any(a["passed"] for a in res.get("old reference", [])):
            return "the old reference solution still passes, so the new behaviour is not tested"
        for a in res.get("old reference", []) if changes_problem and kind != "tighten_efficiency" else []:
            ok = [t for t, o in a["tests"].items() if o == "passed"]
            if len(ok) > len(a["tests"]) / 2:
                return (f"the old reference solution still passes {len(ok)} of {len(a['tests'])} tests, so the usual answer is still "
                        "mostly right. Make the new behaviour matter in at least half of the tests")
        return None

    # ---- the loop ---------------------------------------------------------------------------

    def run(self) -> dict:
        self.versions, self.fresh, status, final = [], 0, "gave up: version limit reached", None
        for i in range(self.cfg.max_versions):
            plan, answer = {"parent": None, "edit": None}, {}
            if i:
                while not answer:
                    plan = self.plan(i)
                    self.say(f"v{i}: {plan['edit']} on v{plan['parent']}")
                    try:
                        answer = self.edit(i, plan)
                    except Declined as e:
                        self.say(f"  the author says this does not suit the task: {e}")
                        if plan["edit"] in self._declined(i):
                            raise Stuck("the author declined every kind of edit") from None
                        self.dir(i).rename(self.run_dir / f"v{i}-declined-{plan['edit']}")
            v = {"i": i, "parent": plan["parent"], "edit": plan["edit"], "size": answer.get("size"),
                 "expected": answer.get("expected"), "summary": answer.get("summary", ""),
                 "predicted": answer.get("predicted"), "reminder": answer.get("reminder"),
                 "variants": answer.get("variants", [])}
            v.update(self.measure(i))
            self.say(f"v{i}: {v['passes']}/{v['n']} passed ({v['verdict']}, by {v['by']})")
            if i:
                self._log(v, plan)
            v.update(self.label(i, v["attempts"]))
            self.versions.append(v)
            if v["verdict"] in ("in", "undecided") and (p := P.without_slips(v)) > self.cfg.hi:
                v["verdict"], v["without_slips"] = "above", round(p, 3)
                self.say(f"v{i}: too easy, because without careless file mistakes about {p:.0%} would pass")
            # An undecided version is close to an edge of the band. If it lies inside, fresh rollouts may settle it.
            inside = v["verdict"] == "undecided" and self.cfg.lo <= v["passes"] / v["n"] <= self.cfg.hi
            if (v["verdict"] == "in" or inside) and not P.defect(v):
                conf = self.confirm(i)
                v["confirm"] = {k: conf[k] for k in ("passes", "n", "ok")}
                self.say(f"v{i}: {conf['passes']}/{conf['n']} passed in fresh rollouts")
                if conf["ok"] and self.noticing(i, conf):
                    v["noticing"] = True
                elif conf["ok"]:
                    status, final = "accepted", i
                    break
                v["attempts"] += conf["attempts"]
                v["passes"], v["n"] = v["passes"] + conf["passes"], v["n"] + conf["n"]
                v["near"] = round(L.near(v["attempts"]), 3)
            self._report("running", None)
        return self._report(status, final)

    def _log(self, v: dict, plan: dict) -> None:
        """One line per variant, written once. The chosen one is logged with its full measurement, and the others
        with their screening rollouts. Rates before and after are for the same solver."""
        before = self.versions[plan["parent"]]
        key = {"run": self.run_dir.name, "version": v["i"]}
        rows = [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []
        if any({k: r.get(k) for k in key} == key for r in rows):
            return
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as f:
            for x in v["variants"]:
                after = v if x["chosen"] else x["screen"]
                if not after["n"]:
                    continue
                row = {**key, "solver": self.runner.solver, "author": self.author.name,
                       "edit": v["edit"], "size": x["size"], "expected": x["expected"], "need": plan["need"],
                       "gain": plan["gain"], "before": [before["passes"], before["n"]],
                       "after": [after["passes"], after["n"]], "near": [before["near"], after["near"]],
                       "measured_by": v["by"] if x["chosen"] else "screen", **P.effect(before, after),
                       "predicted_pass_rate": x["predicted"], "summary": x["summary"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def table(self) -> str:
        out = ["| Version | From | Edit | Predicted | Passed | Tests passed by failed attempts | Failure labels | Change |",
               "|---|---|---|---|---|---|---|---|"]
        for v in self.versions:
            names = [x["label"] for x in v["labels"].values()]
            labels = ", ".join(f"{names.count(k)} {k}" for k in L.LABELS if k in names)
            tried = "" if len(v["variants"]) < 2 else " (screened " + ", ".join(
                f"{x['screen']['passes']}/{x['screen']['n']}{'*' if x['chosen'] else ''}" for x in v["variants"]) + ")"
            conf = f"; confirm {v['confirm']['passes']}/{v['confirm']['n']}" if "confirm" in v else ""
            conf += f"; {v['without_slips']:.0%} without careless mistakes" if "without_slips" in v else ""
            conf += f"; restated {v['reminded']['passes']}/{v['reminded']['n']}" if "reminded" in v else ""
            out.append(f"| v{v['i']} | {'' if v['parent'] is None else 'v%d' % v['parent']} | {v['edit'] or 'as given'} | "
                       f"{'' if v['predicted'] is None else v['predicted']} | {v['passes']}/{v['n']}{conf} | "
                       f"{'%.0f%%' % (100 * v['near']) if v['passes'] < v['n'] else ''} | {labels} | {v['summary']}{tried} |")
        return "\n".join(out) + "\n"

    def _report(self, status: str, final: int | None) -> dict:
        r = {"status": status, "final": final, "solver": self.runner.solver, "config": asdict(self.cfg),
             "fresh_rollouts": self.fresh,
             "versions": [{k: x for k, x in v.items() if k != "attempts"} for v in self.versions]}
        (self.run_dir / "report.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        (self.run_dir / "report.md").write_text(
            f"# {self.run_dir.name}: {status}\n\nSolver: `{r['solver']}`. Band {self.cfg.lo} to {self.cfg.hi}. "
            f"Fresh rollouts: {self.fresh}.\n\n{self.table()}")
        return r
