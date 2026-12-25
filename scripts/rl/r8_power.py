"""Noise and power for the edited-vs-natural experiment (R8). CPU only. Reads the saved
logs of a jing0020/datavalue checkout (branch wip) and changes nothing there.

1. Splits the run-to-run noise of R2, R3, R4 and R6 into held-out sampling
   noise and everything else (training seed, batch composition), so the effect
   of a larger held-out evaluation can be predicted.
2. Simulates the R8 decision: per draw, d = mean over the two pass-rate bands of
   (edited - natural); 95% t-interval over draws; pass if its lower end > -margin.

  python scripts/rl/r8_power.py --datavalue ../datavalue
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--datavalue", type=Path, default=Path("../datavalue"), help="datavalue checkout, read only")
ROOT = ap.parse_args().datavalue
T = {}
for phase in ("r2", "r3", "r4", "r6"):
    for f in sorted((ROOT / "results/rl" / phase).glob("log*.txt")):
        for line in f.read_text().splitlines():
            if line.startswith("RESULT "):
                r = json.loads(line[7:])
                if r["kind"] == "run":
                    T[phase, r["arm"], r["draw"]] = np.array(r["per_task"])

if not T:
    raise SystemExit(f"no R2-R6 logs under {ROOT}/results/rl")

rows, ss, dof, ev_all = [], 0.0, 0, []
for phase in ("r2", "r3", "r4", "r6"):
    arms = sorted({k[1] for k in T if k[0] == phase})
    draws = sorted({k[2] for k in T if k[0] == phase})
    X = np.array([[T[phase, a, d].mean() for d in draws] for a in arms])
    res = X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()   # arm and draw removed
    n = (len(arms) - 1) * (len(draws) - 1)
    ev = np.mean([(v * (1 - v) / 15).sum() / len(v) ** 2 for k, v in T.items() if k[0] == phase])
    rows.append((phase, (res ** 2).sum() / n, ev))
    ss, dof = ss + (res ** 2).sum(), dof + n
    ev_all.append(ev)
print("phase  run sd   from held-out sampling   from everything else")
for phase, v, ev in rows:
    print(f"{phase:5}  {v ** .5:.4f}   {ev ** .5:.4f}                   {max(v - ev, 0) ** .5:.4f}")
ev = float(np.mean(ev_all))
sds = {}
for name, v in (("R2 noise", rows[0][1]), ("all phases pooled", ss / dof), ("R3 noise (worst)", rows[1][1])):
    sds[name] = (2 * (v - ev + ev / 2)) ** 0.5
    print(f"{name}: sd of a paired difference now {(2 * v) ** .5:.4f}, with a doubled held-out set {sds[name]:.4f}")

rng = np.random.default_rng(0)


def power(sd, draws, true, margin, sims=40000):
    d = rng.normal(true, sd / 2 ** 0.5, (sims, draws))       # two bands averaged in each draw
    h = stats.t.ppf(0.975, draws - 1) * d.std(1, ddof=1) / draws ** 0.5
    lo, hi = d.mean(1) - h, d.mean(1) + h
    return (lo > -margin).mean(), (lo > 0).mean(), h.mean()


for name, sd in sds.items():
    for draws in (8, 12, 16, 24):
        p = {t: power(sd, draws, t, 0.005) for t in (0.0, -0.005, 0.003, 0.0073)}
        print(f"{name:18} draws {draws:2}: CI half-width {p[0.0][2]:.4f}; pass if truly equal {p[0.0][0]:.2f}; "
              f"pass if truly at margin {p[-0.005][0]:.3f}; middle-vs-0.25 found if +0.003 {p[0.003][1]:.2f}, "
              f"if +0.0073 {p[0.0073][1]:.2f}")
