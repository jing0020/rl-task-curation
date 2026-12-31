"""Does adapting pay? Tune simulated tasks with the loop's own policy code and stopping rule.

    python scripts/simulate_tuning.py [--tasks 3000]

Only the solver and the author are simulated. A task has a hidden log odds of passing. An edit moves it by
    (the edit type's true effect) x (size) x (how strongly this task responds) + noise.
True type effects differ from the policy's guesses, and the policy does not know them. Every number in
WORLDS is an assumption, so the output compares policies; it does not predict real cost.

Policies:
    adaptive    as in dv/tune/policy.py: learns type effects across tasks and each task's response
    task only   learns each task's response, never the type effects
    guesses     always trusts the starting guesses; still sizes each edit to the remaining gap
    one size    right direction, random type, always medium
"adaptive, 3 variants" also writes three strengths of each edit and screens them with 4 rollouts each.

A "wait" is one step whose rollouts run at the same time: a batch (of 4 unless stated), a screen of all variants, or
the 32 confirming rollouts.
"""
import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.budget import decide  # noqa: E402
from dv.tune import policy as P  # noqa: E402

LO, HI, AIM, MAX_N, CONFIRM, VERSIONS, SCREEN = 0.25, 0.75, 0.5, 32, 32, 6, 4
# (sd of type effects around the guesses, sd of log task response, noise sd per edit, chance an edit backfires)
WORLDS = {"guesses about right": (0.3, 0.2, 0.4, 0.0),
          "guesses off": (0.8, 0.5, 0.7, 0.05),
          "edits barely controllable": (0.8, 0.8, 1.5, 0.15)}
FAIR = {"a": {"label": "real_difficulty"}}


def tune(rng, policy, count, batch, world, effects, log):
    """One task -> (accepted, edits, rollouts, waits, truly in band)."""
    def sample(x, n):
        p = 1 / (1 + math.exp(-x))
        return {"passes": sum(rng.random() < p for _ in range(n)), "n": n, "near": 0.5}
    sd_response, noise, backfire = world[1:]
    response = math.exp(rng.gauss(0, sd_response))
    versions, truth, own, rollouts, waits = [], [], [], 0, 0

    def edited(x, kind, size):
        sign = -1 if rng.random() < backfire else 1
        return x + sign * effects[kind] * size * response + rng.gauss(0, noise)
    for i in range(VERSIONS):
        x, plan, vs, best, screens = rng.gauss(0, 3), {"parent": None, "edit": None}, [], 0, []
        if i:
            v = P.parent(versions, AIM)
            used = [w["edit"] for w in versions if w["parent"] == v["i"]]
            if policy == "one size":
                up = P.level(v) < P.logit(AIM)
                kind = rng.choice([k for k, e in P.EDITS.items() if k not in P.REPAIRS.values() and (k in P.HARDER["problem"] if not up else e.shift > 0)])
                plan = {"edit": kind, "size": 1.0, "expected": P.EDITS[kind].shift, "gain": 1.0}
            else:
                plan = P.choose(v, AIM, log if policy == "adaptive" else [], own if policy != "guesses" else [], used)
            plan["parent"] = v["i"]
            vs = P.variants(v, plan, count)
            xs = [edited(truth[v["i"]], plan["edit"], w["size"]) for w in vs]
            if count > 1:
                screens = [sample(y, SCREEN) for y in xs]
                best = P.pick(v, plan, vs, screens, AIM)
                rollouts, waits = rollouts + SCREEN * count, waits + 1
            x = xs[best]
        k = n = 0
        while (verdict := decide(k, n, LO, HI, max_n=MAX_N)) == "more":
            k, n, waits = k + sample(x, batch)["passes"], n + batch, waits + 1
        rollouts += n
        # Tests are not simulated, so `near` stays at its neutral value.
        new = {"i": i, "parent": plan["parent"], "edit": plan["edit"], "passes": k, "n": n, "near": 0.5, "labels": FAIR}
        for j, w in enumerate(vs):
            before, after = versions[plan["parent"]], new if j == best else screens[j]
            own.append({"edit": plan["edit"], **w, "gain": plan["gain"], "before": [before["passes"], before["n"]],
                        "after": [after["passes"], after["n"]]})
        versions.append(new)
        truth.append(x)
        if verdict == "in":
            c = sample(x, CONFIRM)["passes"]
            rollouts, waits = rollouts + CONFIRM, waits + 1
            if LO <= c / CONFIRM <= HI:
                log += own
                return True, i, rollouts, waits, LO <= 1 / (1 + math.exp(-x)) <= HI
            new["passes"], new["n"] = k + c, n + CONFIRM
    log += own
    return False, VERSIONS - 1, rollouts, waits, False


# (policy, variants per round, rollouts between two looks at the stopping rule)
POLICIES = [("adaptive", 1, 4), ("task only", 1, 4), ("guesses", 1, 4), ("one size", 1, 4), ("adaptive", 3, 4),
            ("adaptive", 4, 4), ("adaptive", 1, 16), ("adaptive", 3, 8), ("adaptive", 3, 16)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", type=int, default=3000)
    ap.add_argument("--log-size", type=int, default=100, help="edits the policy may learn from (the most recent)")
    a = ap.parse_args()
    for name, world in WORLDS.items():
        print(f"\n{name}\n\n| Policy | Accepted within {VERSIONS} versions | Edit rounds per task | Waits per task | "
              "Rollouts per accepted task | Accepted tasks truly in band |\n|---|---|---|---|---|---|")
        for policy, count, batch in POLICIES:
            rows = []
            for block in range(a.tasks // 50):          # 50 tasks share one solver, hence one log and one world
                rng = random.Random(block)
                effects = {k: e.shift + rng.gauss(0, world[0]) for k, e in P.EDITS.items()}
                log = []
                for _ in range(50):
                    rows.append(tune(rng, policy, count, batch, world, effects, log))
                    del log[:-a.log_size]
            ok = [r for r in rows if r[0]]
            print(f"| {policy}{f', {count} variants' if count > 1 else ''}"
                  f"{f', batches of {batch}' if batch != 4 else ''} | {len(ok) / len(rows):.0%} | "
                  f"{np.mean([r[1] for r in rows]):.2f} | {np.mean([r[3] for r in rows]):.1f} | "
                  f"{sum(r[2] for r in rows) / len(ok):.0f} | {np.mean([r[4] for r in ok]):.0%} |")


if __name__ == "__main__":
    main()
