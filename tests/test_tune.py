import json
import random
import re

import pytest

from dv.tune import label as L
from dv.tune import policy as P
from dv.tune import task as T
from dv.tune.author import BadAnswer, CommandAuthor, ManualAuthor, Waiting
from dv.tune.loop import Config, Loop, Stuck

QUOTE = "add two numbers"
ROW = {"run": "x", "solver": "s", "author": "a", "size": 1.0, "expected": -1.0, "gain": 1.0, "before": [8, 8], "after": [4, 8],
       "near": [0.5, 0.5], "predicted_pass_rate": 0.5, "summary": "did it"}


def make_task(d, p, tests="def test_a():\n    pass\n"):
    for rel, text in {"instruction.md": f"{QUOTE}\np={p}\n", "task.toml": "", "solution/solve.sh": "v0",
                      "tests/test.sh": "", "tests/test_solution.py": tests}.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


class FakeRunner:
    """Passes with the probability written in instruction.md. Tests containing BROKEN fail everything."""
    solver = "fake"

    def __init__(self, broken_infra=False):
        self.rng, self.count, self.calls, self.broken = random.Random(0), 0, [], broken_infra

    def _attempt(self, passed):
        self.count += 1
        return {"trial": f"t{self.count}", "passed": passed, "error": None if passed is not None else "Boom: x",
                "tests": {"test_a": "passed", "test_b": "passed" if passed else "failed"},
                "test_messages": {} if passed else {"test_b": "AssertionError"}, "steps": []}

    def rollouts(self, task, n, job):
        self.calls.append("rollouts")
        job.mkdir(parents=True, exist_ok=True)
        if self.broken:
            return [self._attempt(None) for _ in range(n)]
        p = float(re.search(r"p=([\d.]+)", (task / "instruction.md").read_text())[1])
        if "BROKEN" in (task / "tests/test_solution.py").read_text():
            p = 0
        return [self._attempt(self.rng.random() < p) for _ in range(n)]

    def regrade(self, task, source, job):
        self.calls.append("regrade")
        return [self._attempt(self.rng.random() < 0.5) for _ in range(4)]

    def builtin(self, task, agent, n, job):
        ok = agent == "oracle" and (task / "solution/solve.sh").read_text() != "wrong"
        if job.name == "old-reference":
            ok = "new test" not in (task / "tests/test_solution.py").read_text()
        return [self._attempt(ok) for _ in range(n)]


class FakeAuthor:
    """Labels every failure the same way; edits set the pass rate from a list."""
    name = "fake"

    def __init__(self, ps, label="real_difficulty", edit=None):
        self.ps, self.label, self.edit, self.requests = list(ps), label, edit, []

    def ask(self, folder):
        text = (folder / "REQUEST.md").read_text()
        self.requests.append(text)
        if folder.name.startswith("ask-label"):
            names = [f.stem for f in (folder / "evidence").glob("t*.md")]
            return {"labels": {n: {"label": self.label, "quote": QUOTE, "why": ""} for n in names}, "defect": "D"}
        tasks = sorted(folder.glob("task-*"))
        ps = self.ps.pop(0) if self.ps else None
        for j, task in enumerate(tasks):
            if self.edit:
                self.edit(task, len(self.requests))
                continue
            f = task / "instruction.md"
            f.write_text(re.sub(r"p=[\d.]+", f"p={ps[j] if isinstance(ps, list) else ps}", f.read_text()))
            if "`tests/`" in text:
                t = task / "tests/test_solution.py"
                t.write_text(t.read_text() + "# new test\n")
        return {"variants": [{"summary": "changed it", "predicted_pass_rate": 0.5, "reminder": "R"} for _ in tasks]}


def loop(tmp_path, author, p=0.0, runner=None, **cfg):
    task = make_task(tmp_path / "task", p)
    return Loop(task, tmp_path / "run", runner or FakeRunner(), author, Config(**cfg), say=lambda *_: None)


def test_good_task_is_accepted_only_after_fresh_rollouts(tmp_path):
    r = loop(tmp_path, FakeAuthor([]), p=0.5).run()
    assert r["status"] == "accepted" and r["final"] == 0
    assert r["versions"][0]["confirm"]["n"] == 32


def test_hard_task_is_made_easier_and_the_effect_is_logged_once(tmp_path):
    lp = loop(tmp_path, FakeAuthor([0.5]))
    r = lp.run()
    assert r["status"] == "accepted" and r["final"] == 1
    rows = P.read_log([lp.log], "fake", "fake")
    assert [r["measured_by"] for r in rows].count("screen") == 2        # all three variants are logged
    row, = [r for r in rows if r["measured_by"] == "rollouts"]
    assert row["edit"] in ("add_example", "add_hint", "cut_scope") and row["shift"] > 0 and row["before"][0] == 0
    Loop(tmp_path / "task", tmp_path / "run", FakeRunner(), FakeAuthor([]), Config(), say=lambda *_: None)
    assert len(P.read_log([lp.log], "fake", "fake")) == 3
    assert {r["tier"] for r in P.read_log([lp.log], "fake", "fake")} == {2}
    assert {r["tier"] for r in P.read_log([lp.log], "fake", "another author")} == {1}
    assert {r["tier"] for r in P.read_log([lp.log], "another model", "fake")} == {0}


def test_screening_picks_the_variant_in_range_and_measures_it_from_zero(tmp_path):
    a, runner = FakeAuthor([[0.0, 0.5, 1.0]]), FakeRunner()
    r = loop(tmp_path, a, runner=runner).run()
    got = r["versions"][1]
    assert r["status"] == "accepted" and [x["chosen"] for x in got["variants"]] == [False, True, False]
    screened = sum(x["screen"]["n"] for x in got["variants"])
    assert r["fresh_rollouts"] == r["versions"][0]["n"] + screened + got["n"] + 32
    assert "task-3/" in a.requests[1]


def test_one_variant_needs_no_screening(tmp_path):
    r = loop(tmp_path, FakeAuthor([0.5]), variants=1).run()
    assert r["status"] == "accepted" and r["versions"][1]["variants"][0]["screen"] is None


def test_a_lucky_screen_does_not_outweigh_everything_known():
    v0 = v(0, 32)
    plan = {"edit": "add_hint", "size": 1.0, "expected": 3.0, "gain": 1.0}
    vs = P.variants(v0, plan, 3)
    assert [x["target"] for x in vs] == sorted(x["target"] for x in vs)
    assert P.pick(v0, plan, vs, [v(0, 4), v(2, 4), v(4, 4)], 0.5) == 1
    assert len(P.variants(v0, {**plan, "edit": "clarify"}, 3)) == 1


def test_easy_task_is_made_harder(tmp_path):
    r = loop(tmp_path, FakeAuthor([0.5]), p=1.0).run()
    assert r["status"] == "accepted" and P.EDITS[r["versions"][1]["edit"]].shift < 0


def test_overshoot_starts_again_from_the_better_version_and_shows_both(tmp_path):
    a = FakeAuthor([1.0, 0.5])
    r = loop(tmp_path, a, p=0.02).run()
    assert r["status"] == "accepted"
    assert "bracket.md" in a.requests[-2] + a.requests[-1] + a.requests[-3]


def test_a_round_that_straddles_the_band_is_repeated_between_its_variants(tmp_path):
    a = FakeAuthor([[0.0, 0.0, 1.0], [0.5, 0.5, 0.5]])
    run = loop(tmp_path, a, p=1.0)
    r = run.run()
    assert r["status"] == "accepted" and r["final"] == 2
    plans = [json.loads((run.dir(i) / "plan.json").read_text()) for i in (1, 2)]
    assert plans[1]["parent"] == 0 and plans[1]["edit"] == plans[0]["edit"]
    assert "-p=1.0\n+p=0.0" in (run.dir(2) / "ask-edit-0/bracket.md").read_text()
    assert (run.dir(2) / "ask-edit-0/tried.md").read_text().count("of 4 attempts passed") == 3


def test_defects_are_repaired_before_difficulty_is_tuned(tmp_path):
    r = loop(tmp_path, FakeAuthor([], "faulty_tests",
                                  lambda t, _: (t / "tests/test_solution.py").write_text("def test_ok():\n    pass\n")),
             max_versions=2).run()
    assert r["versions"][1]["edit"] == "fix_tests"


def test_old_answers_are_graded_again_after_a_tests_only_edit(tmp_path):
    runner = FakeRunner()
    loop(tmp_path, FakeAuthor([], "faulty_tests",
                              lambda t, _: (t / "tests/test_solution.py").write_text("def test_ok():\n    pass\n")),
         runner=runner, max_versions=2).run()
    assert "regrade" in runner.calls


def test_bad_edits_are_sent_back_with_the_reason(tmp_path):
    def edit(task, n):
        if n == 2:
            (task / "task.toml").write_text("x")                    # not allowed to change
        else:                                                       # the folders hold the last attempt
            (task / "task.toml").write_text("")
            (task / "instruction.md").write_text("p=0.5")
            (task / "solution/solve.sh").write_text("wrong")        # the reference no longer passes
    a = FakeAuthor([], edit=edit)
    with pytest.raises(Stuck, match="reference solution fails"):
        loop(tmp_path, a).run()
    assert "may not change task.toml" in a.requests[2]


def test_harder_edit_must_make_the_old_reference_fail(tmp_path):
    a = FakeAuthor([], edit=lambda t, _: (t / "instruction.md").write_text("p=0.5 extra"))
    log = tmp_path / "log.jsonl"
    lp = loop(tmp_path, a, p=1.0)
    lp.log = log                                                    # remove_hint is not such an edit, so force one
    (lp.dir(1)).mkdir(parents=True)
    (lp.dir(1) / "plan.json").write_text(json.dumps(
        {"parent": 0, "edit": "add_requirement", "size": 1, "need": -2, "expected": -1.4, "gain": 1}))
    with pytest.raises(Stuck, match="old reference solution still passes"):
        lp.run()


def test_problem_edits_may_not_only_add_input_checks(tmp_path):
    for name, body in {"old": "    return sorted(x)[0]\n",
                       "guard": "    if not x:\n        raise ValueError\n    return sorted(x)[0]\n",
                       "real": "    if not x:\n        raise ValueError\n    return sorted(x)[1]\n"}.items():
        (tmp_path / name / "solution").mkdir(parents=True)
        (tmp_path / name / "solution/solution.py").write_text("def f(x):\n" + body)
    assert T.only_checks_added(tmp_path / "old", tmp_path / "guard")
    assert not T.only_checks_added(tmp_path / "old", tmp_path / "real")


def test_harder_edits_follow_the_hardening_setting():
    easy = v(16, 16)
    assert P.choose(easy, 0.5, [], [], [])["edit"] not in P.HARDER["rule"][1:]
    assert P.choose(easy, 0.5, [], [], ["remove_hint"], harden="rule")["edit"] in P.HARDER["rule"]


def test_overlooked_rules_are_spelled_out_once():
    lab = {"a": {"label": "overlooked"}, "b": {"label": "real_difficulty"}}
    assert P.defect({**v(1, 16), "labels": lab, "verdict": "below"}) == "overlooked"
    assert P.defect({**v(1, 16), "labels": lab, "verdict": "above"}) is None
    assert P.defect({**v(1, 16), "labels": lab, "verdict": "below", "edit": "spell_out"}) is None
    assert P.defect({**v(0, 16), "labels": lab, "verdict": "below", "edit": "deepen_logic"}) is None    # recited


def test_a_hard_looking_task_that_a_reminder_solves_is_not_accepted(tmp_path):
    class Overlooks(FakeRunner):
        def rollouts(self, task, n, job):
            if "**R**" in (task / "instruction.md").read_text():
                return [self._attempt(True) for _ in range(n)]
            return super().rollouts(task, n, job)
    a = FakeAuthor([0.5, 0.51])
    lp = loop(tmp_path, a, p=1.0, runner=Overlooks(), max_versions=3)
    (lp.dir(1)).mkdir(parents=True)
    (lp.dir(1) / "plan.json").write_text(json.dumps(
        {"parent": 0, "edit": "deepen_logic", "size": 1, "need": -2, "expected": -1.4, "gain": 1}))
    r = lp.run()
    assert r["status"] != "accepted"
    assert r["versions"][1]["reminded"]["failures_gone"] == 1 and r["versions"][2]["edit"] == "spell_out"
    assert "solvers overlook" in "".join(a.requests)


def test_a_declined_edit_is_replaced_by_another_kind(tmp_path):
    class Picky(FakeAuthor):
        def ask(self, folder):
            if not self.requests:
                self.requests.append("")
                return {"cannot": "no faster way"}
            return super().ask(folder)
    lp = loop(tmp_path, Picky([0.5]), p=1.0)
    r = lp.run()
    declined = lp._declined(1)
    assert r["status"] == "accepted" and declined and r["versions"][1]["edit"] not in declined


def test_a_reminder_that_was_replaced_is_not_used(tmp_path):
    lp = loop(tmp_path, FakeAuthor([]))
    row = lambda i, parent, edit, text: {"i": i, "parent": parent, "edit": edit, "reminder": text}
    lp.versions = [row(0, None, None, None), row(1, 0, "add_step", "group them"), row(2, 1, "cut_scope", "only the first"),
                   row(3, 2, "spell_out", None)]
    assert [lp._reminder(i) for i in range(4)] == ["", "group them", "only the first", "only the first"]


def test_a_renamed_function_does_not_hide_that_the_old_solution_still_works(tmp_path):
    (tmp_path / "old.py").write_text("def f(x):\n    return x\n")
    (tmp_path / "new.py").write_text("def g(x):\n    return x\n")
    T.alias_renamed(tmp_path / "old.py", tmp_path / "new.py")
    ns = {}
    exec((tmp_path / "old.py").read_text(), ns)
    assert ns["g"](1) == 1


def test_the_reminder_goes_after_the_question(tmp_path):
    (tmp_path / "instruction.md").write_text("Question\n\n---\n\nWrite it to x.py\n")
    T.add_reminder(tmp_path, "Mind this.")
    assert (tmp_path / "instruction.md").read_text() == "Question\n\n**Mind this.**\n\n---\n\nWrite it to x.py\n"


def test_an_author_command_that_fails_stops_the_run(tmp_path):
    with pytest.raises(Stuck, match="not signed in"):
        loop(tmp_path, CommandAuthor("echo not signed in; exit 1")).run()


def test_infrastructure_failures_stop_the_loop_and_never_count(tmp_path):
    with pytest.raises(Stuck, match="no valid result"):
        loop(tmp_path, FakeAuthor([]), runner=FakeRunner(broken_infra=True)).run()


def test_labels_need_a_quote_from_the_evidence(tmp_path):
    make_task(tmp_path / "task", 0)
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/t1.md").write_text("AssertionError here")
    ok = {"labels": {"t1": {"label": "real_difficulty", "quote": "AssertionError  here", "why": ""}}}
    L.check(ok, tmp_path, ["t1"])
    for bad in ({"quote": "never written anywhere"}, {"label": "bad luck"}):
        with pytest.raises(BadAnswer):
            L.check({"labels": {"t1": {**ok["labels"]["t1"], **bad}}}, tmp_path, ["t1"])
    with pytest.raises(BadAnswer):
        L.check(ok, tmp_path, ["t1", "t2"])


def v(k, n, near=0.5, i=0, edit=None, label="real_difficulty", parent=None):
    return {"i": i, "passes": k, "n": n, "near": near, "edit": edit, "parent": parent, "labels": {"a": {"label": label}}}


def test_per_test_results_separate_nearly_solved_from_hopeless():
    assert P.level(v(0, 8, 0.0)) < P.level(v(0, 8, 0.5)) < P.level(v(0, 8, 0.95)) < P.level(v(1, 8, 0.0))


def test_edit_choice_learns_from_the_log():
    row = {"edit": "cut_scope", "size": 1.0, "expected": 1.6, "gain": 1, "before": [8, 32], "after": [8, 32]}
    assert P.choose(v(0, 8), 0.5, [], [], [])["edit"] == "cut_scope"
    assert P.choose(v(0, 8), 0.5, [row] * 20, [], [])["edit"] == "add_hint"       # cut_scope was shown to do nothing
    assert 0 < P.expected_shift("cut_scope", [row]) < 1.6


def test_size_adapts_to_how_this_task_responds():
    weak = [{"edit": "add_hint", "size": 1.0, "expected": 1.5, "gain": 1, "before": [8, 32], "after": [8, 32]}] * 3
    assert P.gain([]) == 1 and P.gain(weak) < 0.6
    assert P.choose(v(2, 8), 0.5, [], weak, [])["size"] > P.choose(v(2, 8), 0.5, [], [], [])["size"]


def test_next_edit_starts_from_the_best_sound_version():
    vs = [v(3, 16), v(0, 16, i=1, edit="add_hint", parent=0)]
    assert P.parent(vs, 0.5)["i"] == 0                              # the edit went the wrong way
    vs.append(v(0, 16, i=2, edit="add_hint", label="unclear_task"))
    assert P.parent(vs, 0.5)["i"] == 2                              # a broken version is repaired first
    vs.append(v(0, 16, i=3, edit="clarify"))
    assert P.parent(vs, 0.5)["i"] == 3                              # and versions from before it are left alone


def test_expected_test_list_follows_an_edit(tmp_path):
    t = make_task(tmp_path, 0, "def test_x():\n    pass\n\ndef test_y():\n    pass\n")
    (t / "tests/expected_tests.json").write_text('["test_x"]')
    T.sync_expected_tests(t)
    assert json.loads((t / "tests/expected_tests.json").read_text()) == ["test_x", "test_y"]


def test_authors_only_exchange_files(tmp_path):
    with pytest.raises(Waiting):
        ManualAuthor().ask(tmp_path)
    assert CommandAuthor("echo '{\"summary\": \"x\"}' > answer.json; : {prompt}").ask(tmp_path) == {"summary": "x"}
    (tmp_path / "answer.json").write_text("nope")
    with pytest.raises(BadAnswer):
        ManualAuthor().ask(tmp_path)


def test_no_passes_before_and_after_is_not_logged_as_progress():
    assert P.effect(v(0, 8), v(0, 4))["shift"] == 0
    assert P.effect(v(0, 8), v(2, 4))["shift"] > 0


def test_a_timeout_before_the_first_answer_is_not_a_failed_attempt(tmp_path, monkeypatch):
    from dv.tune import harbor_io
    (tmp_path / "job.done").touch()
    trial = {"trial": "t", "passed": False, "error": "AgentTimeoutError: x", "steps": []}
    monkeypatch.setattr(harbor_io, "read_job", lambda _: [dict(trial), {**trial, "steps": [{"source": "agent"}]},
                                                          {**trial, "error": None}])
    got = harbor_io.Harbor("a").rollouts(tmp_path, 3, tmp_path / "job")
    assert [a["passed"] for a in got] == [None, False, False]


def test_accepted_runs_export_as_datavalue_tasks(tmp_path):
    from dv.harbor_tasks import write_task
    from dv.tune.export import export
    src = {"id": "Demo_1_I", "question": "Add two numbers.", "tests": "def test_a():\n    assert add(1, 2) == 3\n",
           "solution": "def add(a: int, b=0):\n    \"\"\"Sum.\"\"\"\n    return a + b\n", "signatures": ["def add(a: int, b=0):"],
           "subset": "Demo", "difficulty": "easy"}
    r = loop(tmp_path, FakeAuthor([0.5])).run()
    T.shutil.rmtree(tmp_path / "run/v1/task")
    T.copy(T.Path(write_task(src, str(tmp_path / "made"))), tmp_path / "run/v1/task")
    got = export(tmp_path / "run", r)
    assert (got["question"], got["signatures"], got["parent_id"]) == (src["question"], src["signatures"], "Demo_1_I")
    assert got["edits"] == [r["versions"][1]["edit"]] and got["rounds"] == 1 and got["confirm_n"] == 32


def test_own_results_outweigh_those_of_other_solvers():
    row = lambda k, tier: {**ROW, "edit": "generalize", "after": [k, 32], "before": [31, 32], "size": 1.0,
                           "expected": -1.4, "gain": 1.0, "tier": tier}
    guess = P.EDITS["generalize"].shift
    others = [row(0, 0)] * 40
    assert P.expected_shift("generalize", others) < guess - 0.5                      # a new pair starts from others' results
    start, own = P.expected_shift("generalize", others), P.expected_shift("generalize", [row(30, 2)] * 6)
    mixed = P.expected_shift("generalize", others + [row(30, 2)] * 6)
    assert start < mixed < own and mixed - start > 3 * (own - mixed)                  # and soon follows its own


def test_authors_see_results_of_this_solver_first(tmp_path):
    row = lambda k, tier: {**ROW, "edit": "add_step", "after": [k, 8], "tier": tier, "summary": f"tier{tier}"}
    text = P.experience([row(0, 0), row(8, 2), row(4, 2)], ("add_step",), 0.25, 0.75)
    assert text.index("tier2") < text.index("tier0") and "Too easy" in text and "Too hard" in text
    assert "tier0" not in P.experience([row(0, 0)] + [row(4, 2)] * P.FEW, ("add_step",), 0.25, 0.75)
    assert P.experience([row(4, 2)], ("generalize",), 0.25, 0.75) == ""


def test_careless_mistakes_do_not_make_a_task_hard(tmp_path):
    r = loop(tmp_path, FakeAuthor([0.5], "broken_file"), p=0.5, max_versions=2).run()
    assert r["status"] != "accepted" and r["versions"][0]["verdict"] == "above"
    assert P.EDITS[r["versions"][1]["edit"]].shift < 0                               # so it is made harder, not easier


def test_an_easy_task_is_not_spelled_out():
    lab = {"a": {"label": "overlooked"}}
    assert P.defect({**v(25, 32), "labels": lab, "verdict": "undecided"}) is None


def test_a_zero_in_four_rollouts_is_weak_evidence():
    row = {"edit": "add_hint", "size": 1.0, "expected": 1.0, "gain": 1, "before": [4, 32]}
    few, many = ({**row, "after": a} for a in ([0, 4], [0, 32]))
    assert P.expected_shift("add_hint", [many]) < P.expected_shift("add_hint", [few]) < 1
    assert P.expected_shift("add_hint", [few]) > 0.4
