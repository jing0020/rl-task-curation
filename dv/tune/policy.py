"""Which single edit to make next, from which version, and how big.

All sizes are changes in the log odds of passing. What an edit type is expected to do starts as a
guess and is corrected in two ways: by the logged edits of earlier runs, where the same solver and author
count most, and by how edits have been landing on the task at hand.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .label import DEFECTS, NOT_THE_TASK


@dataclass(frozen=True)
class Edit:
    shift: float            # GUESS: expected change in log odds, until the log says otherwise
    may_change: tuple       # path prefixes the author may touch
    what: str


I, TS, S = "instruction.md", "tests/", "solution/"
EDITS = {
    # repairs: chosen from the failure labels, whatever the pass rate is
    "clarify": Edit(0.8, (I,), "Remove the ambiguity or gap named under Defect. State what the tests already "
                               "require. Do not give away how to solve it."),
    "fix_tests": Edit(1.0, (TS, S), "Correct the tests, or the reference solution, so that they agree with "
                                    "instruction.md. Do not change what a correct answer is."),
    "spell_out": Edit(1.0, (I,), "State the rule named under Defect so that nobody can miss it: early, in a sentence of its "
                                 "own, as an instruction, and in an example. Change nothing about what is asked and do not "
                                 "say how to do it."),
    # easier
    "add_example": Edit(0.6, (I,), "Add worked input and output examples that cover the case most attempts get wrong."),
    "add_hint": Edit(1.0, (I,), "Add a hint about the step most attempts get wrong."),
    "cut_scope": Edit(1.6, (I, TS, S), "Drop or simplify the requirement most attempts fail, in the instruction, the "
                                       "tests and the reference solution together."),
    # harder
    "remove_hint": Edit(-0.6, (I,), "Remove guidance on how to solve the task. Every fact needed to know what a "
                                    "correct answer is must stay."),
    "deepen_logic": Edit(-1.6, (I, TS, S), "Change one condition of the main computation so that the usual solution no "
                                           "longer works and has to be thought through again: what counts, what may be "
                                           "combined, or how one element depends on the others."),
    "add_step": Edit(-1.6, (I, TS, S), "Make the result need one more real computation that builds on the present one."),
    "generalize": Edit(-1.4, (I, TS, S), "Generalise the problem so that the present one is a special case, for example any k "
                                         "instead of 2, or a nested or two-dimensional input. A parameter may be added."),
    "tighten_efficiency": Edit(-1.6, (I, TS, S), "State input sizes for which the obvious approach is too slow, so that a "
                                                 "better algorithm is needed, and test one such input. A test is stopped "
                                                 "after 10 seconds."),
    # harder by adding rules; only with hardening="rule"
    "harder_cases": Edit(-0.9, (I, TS, S), "Extend the task to inputs the easy approach gets wrong. State the new "
                                           "behaviour in the instruction, test it, and update the reference solution."),
    "add_requirement": Edit(-1.4, (I, TS, S), "Add one requirement that interacts with the existing ones. State it "
                                              "in the instruction, test it, and update the reference solution."),
}
# The ways to make a task harder. "problem" changes what has to be worked out. "rule" adds something to follow, which
# on small solvers mostly tests whether they notice it (docs/tuning_loop.md).
HARDER = {"problem": ("remove_hint", "deepen_logic", "add_step", "generalize", "tighten_efficiency"),
          "rule": ("remove_hint", "harder_cases", "add_requirement")}
NEW_BEHAVIOUR = {k for ks in HARDER.values() for k in ks} - {"remove_hint"}
REPAIRS = {"unclear_task": "clarify", "faulty_tests": "fix_tests", "overlooked": "spell_out"}
OVERLOOKED_SHARE = 1 / 2    # GUESS: spell the rule out once this share of the fair failures only overlooked it
DEFECT_SHARE = 1 / 3        # GUESS: repair first once this share of the labelled failures is a defect
PRIOR_SD = 1.0              # GUESS: how far off the guessed shifts may be
# GUESS: how much an edit type's effect differs between solvers, and between authors for one solver. However many results
# there are from others, they never make the expectation surer than this, so a pair's own results soon take over.
SOLVER_SD, AUTHOR_SD = 1.5, 0.7
EDIT_SD = 0.7               # GUESS: how much two edits of the same type and size differ
# Strengths of the variants written per round, relative to the predicted best one. GUESS.
SPREAD = {1: (1.0,), 2: (0.7, 1.5), 3: (0.5, 1.0, 1.75), 4: (0.4, 0.8, 1.3, 2.0)}
GAIN_SD = 0.5               # GUESS: how much tasks differ in how strongly they respond to edits


# ---- pass counts as log odds ---------------------------------------------------------------------

def logit(p: float) -> float:
    return math.log(p / (1 - p))


def level(v: dict) -> float:
    """Log odds of passing, kept finite at 0/n and n/n by adding one pseudo-attempt.

    With no pass at all, `near` (the average share of tests the failed attempts passed) says how much
    of the pseudo-attempt counts as a pass. The numbers were fitted on datavalue's saved rollouts
    (scripts/check_per_test_signal.py), where `near` turned out to say little. It steers edits only;
    whether a task is in the band is judged on full passes.
    """
    if "without_slips" in v:        # set by the loop on a version that only careless mistakes brought into the band
        return logit(min(v["without_slips"], (v["n"] + 0.5) / (v["n"] + 1)))
    a = 0.17 + 0.18 * v.get("near", 0.5) if v["passes"] == 0 else 0.5
    return math.log((v["passes"] + a) / (v["n"] - v["passes"] + 1 - a))


def level_var(v: dict) -> float:
    return 1 / (v["passes"] + 0.5) + 1 / (v["n"] - v["passes"] + 0.5)


def effect(before: dict, after: dict) -> dict:
    """What an edit did, with the standard error that comes from counting passes.

    Never passing before and after (or always) shows no movement; the pseudo-attempt alone would suggest some.
    """
    before, after = ({k: v[k] for k in ("passes", "n", "near") if k in v} for v in (before, after))
    flat = before["passes"] == after["passes"] == 0 or all(v["passes"] == v["n"] for v in (before, after))
    return {"shift": 0.0 if flat else round(level(after) - level(before), 3),
            "se": round((level_var(before) + level_var(after)) ** 0.5, 3)}


# ---- what an edit is expected to do ----------------------------------------------------------------

def read_log(paths: list[Path], solver: str, author: str) -> list[dict]:
    """The logged edits, each marked with how close it is to this solver and author:
    2 the same pair, 1 the same solver with another author, 0 another solver.

    The first path is the current log. Runs in the others get the file's name in front, so that they are not taken
    for a current run of the same name."""
    rows = []
    for i, p in enumerate(paths):
        for r in map(json.loads, filter(str.strip, p.read_text().splitlines())) if p.exists() else []:
            rows.append({**r, "run": f"{p.stem}/{r['run']}"} if i else r)
    return [{**r, "tier": 0 if r["solver"] != solver else 1 + (r["author"] == author)} for r in rows]


def evidence(r: dict) -> tuple[float, float]:
    """What a logged edit says about its shift -> (shift, variance).

    Log odds of a few rollouts mislead: 0/4 looks like a huge drop, though it is common at a 30% pass rate. So the
    result is compared with what was predicted, in passes, and the prediction is corrected by the surprise
    (one Newton step for a binomial). A result that hardly tells anything gets a large variance.
    """
    (k0, n0), (k, n) = r["before"], r["after"]
    before = {"passes": k0, "n": n0, "near": r.get("near", [0.5])[0]}
    predicted = r["gain"] * r["expected"]
    x = min(max(level(before) + predicted, -3.0), 3.0)
    p = 1 / (1 + math.exp(-x))
    info = n * p * (1 - p)
    return x - level(before) + (k - n * p) / info, 1 / info + level_var(before)


def expected_shift(kind: str, others: list[dict]) -> float:
    """Shift of a medium-sized edit: the guess, updated with this type's results on other tasks.

    Precise results count for more. Results from other solvers come first, then other authors, then this pair, and
    before each closer group the certainty gained so far is capped. So a new pair starts from what others saw and
    moves to its own results as they come in. Results on the task at hand go into gain() instead.
    """
    mean, den = EDITS[kind].shift, 1 / PRIOR_SD**2
    for tier, sd in enumerate((SOLVER_SD, AUTHOR_SD, None)):
        rows = [r for r in others if r["edit"] == kind and r.get("tier", 2) == tier]
        num = mean * den
        for r in rows:
            shift, var = evidence(r)
            w = r["size"]**2 / (var + EDIT_SD**2)
            num, den = num + w * shift / r["size"], den + w
        mean = num / den
        if rows and sd:
            den = min(den, 1 / sd**2)
    return mean


def gain(own: list[dict]) -> float:
    """How strongly this task responds to edits: 1 as expected, below 1 less, above 1 more."""
    num = den = 1 / GAIN_SD**2
    for r in own:
        if r["edit"] not in REPAIRS.values():
            shift, var = evidence(r)
            w = 1 / (var + EDIT_SD**2)
            num, den = num + w * shift * r["expected"], den + w * r["expected"] ** 2
    return min(max(num / den, 0.3), 3.0)


# ---- choosing --------------------------------------------------------------------------------------

def defect(v: dict) -> str | None:
    """The label to repair, or None if the failures mostly say something fair about the solver and the problem.

    Overlooked rules count only where they make a task look harder than it is: not in a task that is too easy,
    not in an untouched task that is in the band, not in one that more than half of the attempts pass, and not again
    after the rule was spelled out.
    """
    found = [x["label"] for x in v["labels"].values() if x["label"] not in NOT_THE_TASK]
    bad = {d: found.count(d) for d in DEFECTS}
    if found and sum(bad.values()) / len(found) >= DEFECT_SHARE:
        return max(bad, key=bad.get)
    if v.get("noticing"):                   # measured by the loop: restating the rules made the failures go away
        return "overlooked"
    # If every attempt at a new problem falls back on the usual answer, saying it louder did not help (0/8 twice in
    # the runs), so the loop goes back to the easier version instead.
    recited = v["edit"] in NEW_BEHAVIOUR and v["passes"] == 0
    matters = v.get("verdict") != "above" and not (v.get("verdict") == "in" and v["edit"] is None) and not recited \
        and v["passes"] <= v["n"] / 2
    if found and matters and v["edit"] != "spell_out" and found.count("overlooked") / len(found) >= OVERLOOKED_SHARE:
        return "overlooked"
    return None


def without_slips(v: dict) -> float:
    """The pass rate if no attempt were lost to a careless file mistake: those failures say nothing about the task."""
    names = [x["label"] for x in v["labels"].values()]
    p = v["passes"] / max(v["n"], 1)
    return p + (1 - p) * sum(x in NOT_THE_TASK for x in names) / max(len(names), 1)


def parent(versions: list[dict], aim: float) -> dict:
    """Edit the newest version if it is broken, else the sound version closest to the target.

    So after an edit that went the wrong way or too far, the next one starts from the better version.
    Versions from before a repair are never edited again, because they still have the defect.
    """
    last = versions[-1]
    if defect(last):
        return last
    since = max((v["i"] for v in versions if v["edit"] in ("clarify", "fix_tests")), default=0)
    sound = [v for v in versions if v["i"] >= since and not defect(v)]
    return min(reversed(sound), key=lambda v: abs(level(v) - logit(aim)))


def straddle(last: dict, lo: float, hi: float) -> tuple[dict, dict] | None:
    """The weakest variant of the last round that was still too hard and the strongest that was still too easy.

    If a round has both, the target lies between two versions of one edit, which is a better lead than
    a new edit type. The chosen variant counts with its full measurement, the others with their screens.
    """
    rate = {}
    for j, x in enumerate(last["variants"]):
        r = last if x["chosen"] else x["screen"]
        if r and r["n"]:
            rate[j] = r["passes"] / r["n"]
    easy, hard = [j for j in rate if rate[j] > hi], [j for j in rate if rate[j] < lo]
    if not easy or not hard or last["edit"] in REPAIRS.values():
        return None
    return last["variants"][min(easy, key=rate.get)], last["variants"][max(hard, key=rate.get)]


def choose(v: dict, aim: float, others: list[dict], own: list[dict], used: list[str], keep: str | None = None,
           harden: str = "problem") -> dict:
    """The next edit of version `v`. `used` lists edit types already tried from it; `keep` fixes the type.
    `harden` says which kinds of harder edit are allowed.

    need      change in log odds that would reach the target
    size      1 is a medium edit; from 0.5 to 2
    expected  the change this edit should bring, before the task's gain
    """
    need, g = logit(aim) - level(v) or 1e-9, gain(own)
    broken = defect(v)
    if broken:
        kind = REPAIRS[broken]
        return {"edit": kind, "size": 1.0, "need": round(need, 2), "expected": round(expected_shift(kind, others), 2),
                "gain": round(g, 2)}
    # A "harder" type is never used to make a task easier, and types that the log shows to do nothing
    # or the opposite are dropped while another type is left.
    kinds = [k for k in EDITS if k not in REPAIRS.values() and EDITS[k].shift * need > 0
             and (EDITS[k].shift > 0 or k in HARDER[harden])]
    sign = 1 if need > 0 else -1
    shifts = {k: expected_shift(k, others) for k in kinds}
    fits = {k: s for k, s in shifts.items() if s * sign > 0.1} or {k: EDITS[k].shift for k in kinds}
    kind = keep or min(fits, key=lambda k: (used.count(k), abs(g * fits[k] - need)))
    size = min(max(need / (g * fits.get(kind, EDITS[kind].shift)), 0.5), 2.0)
    return {"edit": kind, "size": round(size, 2), "need": round(need, 2), "expected": round(size * fits.get(kind, EDITS[kind].shift), 2),
            "gain": round(g, 2)}


def variants(v: dict, plan: dict, count: int) -> list[dict]:
    """Different strengths of the planned edit, weakest first -> [{size, expected, target}].

    `target` is the pass rate the variant should land on; the author gets it as the measure of strength.
    A repair has no strength, so there is one variant of it.
    """
    out = []
    for f in SPREAD[1 if plan["edit"] in REPAIRS.values() else count]:
        x = level(v) + plan["gain"] * plan["expected"] * f
        out.append({"size": round(plan["size"] * f, 2), "expected": round(plan["expected"] * f, 2),
                    "target": round(1 / (1 + math.exp(-x)), 2)})
    return out


def pick(v: dict, plan: dict, vs: list[dict], screens: list[dict], aim: float) -> int:
    """Which variant to go on with, from a few screening rollouts each.

    A handful of rollouts is mostly luck, so each result is averaged with what the variant was
    expected to do, weighted by how uncertain each is. The screen only picks; it never accepts.
    """
    def distance(j):
        prior = level(v) + plan["gain"] * vs[j]["expected"]
        w0, w1 = 1 / (level_var(v) + EDIT_SD**2 + (GAIN_SD * vs[j]["expected"])**2), 1 / level_var(screens[j])
        return abs((w0 * prior + w1 * level(screens[j])) / (w0 + w1) - logit(aim))
    return min(range(len(vs)), key=distance)


def bracket(versions: list[dict], aim: float) -> tuple[dict | None, dict | None]:
    """The closest measured versions on the easy and on the hard side of the target."""
    def near(v):
        return abs(level(v) - logit(aim))
    return (min((v for v in versions if level(v) > logit(aim)), key=near, default=None),
            min((v for v in versions if level(v) <= logit(aim)), key=near, default=None))


FEW = 12        # GUESS: with fewer results than this from the pair itself, the author also sees those of others


def experience(log: list[dict], kinds: tuple, lo: float, hi: float) -> str:
    """What edits of these kinds did on other tasks, for the author to size new ones by. Empty if nothing is logged.

    Nothing here is advice written by hand, so it follows whichever solver and author the log is about.
    """
    names = {2: "This solver, edited by you or an author like you", 1: "This solver, edited by another author",
             0: "Other solvers. What was too hard for them may be easy for this one, or the other way round"}
    out, seen = [], 0
    rows = [r for r in log if r["edit"] in kinds]
    for tier in (2, 1, 0):
        got = [r for r in rows if r["tier"] == tier]
        if not got or (tier < 2 and seen >= FEW):
            continue
        seen += len(got)
        guess = [(r["predicted_pass_rate"], r["after"][0] / r["after"][1]) for r in got if r.get("predicted_pass_rate") is not None]
        out.append(f"## {names[tier]}\n")
        if len(guess) >= 5:
            a, b = (sum(x) / len(guess) for x in zip(*guess))
            out.append(f"Authors predicted a pass rate of {a:.0%} on average, and {b:.0%} was measured. Correct your own predictions for that.\n")
        groups = {"Too hard": [], "In the band": [], "Too easy": []}
        for r in got:
            p = r["after"][0] / r["after"][1]
            groups["Too hard" if p < lo else "Too easy" if p > hi else "In the band"].append(r)
        for name, rs in groups.items():
            # The best measured and most recent ones; a few are enough to see the pattern.
            rs = sorted(reversed(rs), key=lambda r: -r["after"][1])[:8]
            out += [f"{name}:\n" + "\n".join(
                f"- {r['before'][0]}/{r['before'][1]} -> {r['after'][0]}/{r['after'][1]}, `{r['edit']}`: {r['summary']}" for r in rs) + "\n"] if rs else []
    return "\n".join(out)


def summary(log: list[dict]) -> str:
    out = ["| Edit | Times | Guess | Mean shift per medium edit | Now expected | Wrong direction |",
           "|---|---|---|---|---|---|"]
    for k, e in EDITS.items():
        r = [x for x in log if x["edit"] == k and x["tier"] == 2]
        if r:
            out.append(f"| {k} | {len(r)} | {e.shift:+.1f} | {sum(x['shift'] / x['size'] for x in r) / len(r):+.2f} | "
                       f"{expected_shift(k, log):+.2f} | {sum(x['shift'] * e.shift < 0 for x in r)} |")
    return "\n".join(out)
