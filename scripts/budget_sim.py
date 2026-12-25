"""Simulate rollout budget rules for the task-tuning loop (no GPU, about 2 min).

1. Fit the spread of true pass rates in the two measured pools, removing the noise
   of 8 to 34 rollouts per task (dv/budget.py: fit_zoib, checked with fit_npmle).
2. One version of a task: exact rollouts and error rates of each rule.
3. Whole loop (measure, edit, remeasure), under an ASSUMED edit model.
4. Check against real outcomes: replay the rule on real rollouts, compare with the
   prediction of a fit that never saw those tasks, and look at held-back rollouts.
Writes results/budget/report.md and budget.json. Reads two files from a checkout of
jing0020/datavalue (--data).

  python scripts/budget_sim.py --data ../datavalue --band 0.15 0.35 --band 0.25 0.75
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dv.budget import (ACCEPT, EASIER, HARDER, SAMPLE, beta_prior, evaluate, fit_npmle, fit_zoib,  # noqa: E402
                       operate, rule_fixed, rule_interval, rule_posterior, simulate_loop)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, default=ROOT.parent / "datavalue", help="datavalue checkout")
ap.add_argument("--band", type=float, nargs=2, action="append", help="target band; repeatable")
ap.add_argument("--accept", type=float, default=0.8)
ap.add_argument("--edit", type=float, default=0.2)
ap.add_argument("--max-n", type=int, default=96)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--tasks", type=int, default=40000, help="simulated tasks per loop")
ap.add_argument("--boot", type=int, default=100)
ap.add_argument("--out", default=str(ROOT / "results/budget"))
a = ap.parse_args()
BANDS = [tuple(b) for b in a.band or [(0.15, 0.35), (0.25, 0.75)]]
# ASSUMED edit models: (share of the requested logit shift that happens, noise sd in logits)
EDITS = {"good": (1.0, 0.5), "typical": (0.7, 1.0), "poor": (0.4, 1.5)}
rng = np.random.default_rng(0)
md, dump = ["# Rollout budget simulation", "", "Written by `scripts/budget_sim.py`; read `docs/rollout_budget.md` first.", ""], {}


def table(head, rows):
    md.extend(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
    md.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    md.append("")


def pct(x):
    return f"{100 * x:.0f}%"


def recommended(band, cap=None):
    return rule_posterior(band, None, cap or a.max_n, a.accept, a.edit, cut=a.accept, first=a.batch, step=a.batch)


# ---------- 1. pools ----------
pool = json.loads((a.data / "data/rl/r2_pool.json").read_text())["tasks"]
kod_k = np.array([round(t["p"] * 8) for t in pool.values()])
kod_n = np.full(len(kod_k), 8)
meta = pd.read_parquet(a.data / "data/meta_all.parquet")
swe = meta.groupby("instance_id").resolved.agg(["sum", "count"])
DATA = {"repository": (swe["sum"].to_numpy(), swe["count"].to_numpy()), "KodCode": (kod_k, kod_n)}
prior, np_prior, rows = {}, {}, []
for name, (k, n) in DATA.items():
    z, ll = fit_zoib(k, n)
    prior[name] = beta_prior(**z)
    np_prior[name], bound = fit_npmle(k, n)
    dump[f"fit_{name}"] = dict(z, loglik=ll, npmle_loglik=bound)
    rows.append([name, len(k), int(n.sum()), pct((k == 0).mean()), pct((k == n).mean()),
                 *(f"{pct(prior[name].w[prior[name].in_band(b)].sum())} / {pct(np_prior[name].w[np_prior[name].in_band(b)].sum())}"
                   for b in BANDS), f"{ll:.0f} / {bound:.0f}"])
prior["flat"] = beta_prior()
md += ["## 1. Pools", "", "In-band shares are of true pass rates, from the parametric / nonparametric fit.", ""]
table(["pool", "tasks", "rollouts", "never pass", "always pass", *(f"truly in {b[0]}–{b[1]}" for b in BANDS),
       "log likelihood / upper bound"], rows)

# ---------- 2 and 3. rules ----------
for band in BANDS:
    target = sum(band) / 2
    rules = {f"fixed {n}": rule_fixed(n, band) for n in (4, 8, 16, 32, 64, 96)}
    rules[f"90% interval, max {a.max_n}"] = rule_interval(band, a.max_n, first=a.batch, step=a.batch)
    rules["0.8 / 0.2, batches of 8, max 32"] = rule_posterior(band, None, 32, .8, .2, cut=.8, first=8, step=8)
    rules[f"{a.accept} / {a.edit}, batches of 8, max {a.max_n}"] = rule_posterior(
        band, None, a.max_n, a.accept, a.edit, cut=a.accept, first=8, step=8)
    for cap in sorted({32, 64, 96, a.max_n}):
        rules[f"{a.accept} / {a.edit}, max {cap}"] = recommended(band, cap)
    rules["... undecided leans to accept"] = rule_posterior(band, None, a.max_n, a.accept, a.edit, cut=.5, first=a.batch, step=a.batch)
    rules["accept at 0.7"] = rule_posterior(band, None, a.max_n, .7, a.edit, cut=.7, first=a.batch, step=a.batch)
    rules["accept at 0.9"] = rule_posterior(band, None, a.max_n, .9, a.edit, cut=.9, first=a.batch, step=a.batch)
    key = f"{band[0]}-{band[1]}"
    dump[key] = {}

    md += [f"## 2. One version of a task, band {band[0]}–{band[1]}", "",
           "Exact, repository pool. Wrong accept: share of accepted tasks outside the band (in brackets, by more than "
           "0.05). Wrong edit: share of in-band tasks not accepted.", ""]
    rows = []
    for name, t in rules.items():
        r = {q: evaluate(t, prior[q], band) for q in prior}
        dump[key][name] = {"one_version": r}
        s = r["repository"]
        rows.append([name, f"{s['rollouts']:.1f}", f"{s['rollouts_in_band']:.0f}",
                     f"{pct(s['wrong_accept'])} ({pct(s['far_accept'])})", pct(s["wrong_edit"]),
                     *(f"{r[q]['rollouts']:.1f}, {pct(r[q]['wrong_accept'])}, {pct(r[q]['wrong_edit'])}" for q in ("KodCode", "flat"))])
    table(["rule", "rollouts per task", "rollouts, in-band tasks", "wrong accept", "wrong edit",
           "KodCode pool: rollouts, wrong accept, wrong edit", "flat pool: same"], rows)

    rec = recommended(band)
    cost, out = operate(rec, prior["repository"].p)
    w = prior["repository"].w
    late = operate(np.where(np.arange(a.max_n + 1)[:, None] < a.max_n, rec, 0), prior["repository"].p)[1][:, 1:].sum(1)
    dump[key]["reach_cap_all"] = float((w * (1 - late)).sum())
    inb = prior["repository"].in_band(band)
    dump[key]["reach_cap_in_band"] = float((w * (1 - late))[inb].sum() / w[inb].sum())
    k, n = DATA["repository"]
    boot = []
    for _ in range(a.boot):
        i = rng.integers(0, len(k), len(k))
        r = evaluate(rec, beta_prior(**fit_zoib(k[i], n[i])[0]), band)
        boot.append((r["rollouts"], r["wrong_accept"], r["wrong_edit"]))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    npm = evaluate(rec, np_prior["repository"], band)
    dump[key]["bootstrap"] = dict(lo=lo.tolist(), hi=hi.tolist())
    dump[key]["npmle"] = npm
    md += [f"Recommended rule, 95% interval from resampling tasks: rollouts {lo[0]:.1f}–{hi[0]:.1f}, wrong accept "
           f"{pct(lo[1])}–{pct(hi[1])}, wrong edit {pct(lo[2])}–{pct(hi[2])}. With the nonparametric fit instead: "
           f"{npm['rollouts']:.1f}, {pct(npm['wrong_accept'])}, {pct(npm['wrong_edit'])}. It reaches {a.max_n} rollouts undecided or "
           f"just deciding on {100 * dump[key]['reach_cap_all']:.1f}% of all tasks and {pct(dump[key]['reach_cap_in_band'])} of in-band ones.", ""]

    md += [f"## 3. Whole loop, band {band[0]}–{band[1]}", "",
           "Repository pool, at most 6 versions per task. **The edit models are assumptions.** Each cell: share of delivered "
           "tasks truly in band; share of tasks delivered; rollouts per good delivered task; and cost per good task if an edit costs as much as 8 "
           "(32) rollouts.", ""]
    rows = []
    for name, t in rules.items():
        cells = []
        for e, (g, s) in EDITS.items():
            r = simulate_loop(t, prior["repository"], band, target, g, s, edit_cost=8, tasks=a.tasks)
            c32 = (r["rollouts"] + 32 * r["edits"]) * r["rollouts_per_good"] / r["rollouts"]
            dump[key][name][f"loop_{e}"] = dict(r, cost_per_good_32=c32)
            cells.append(f"{pct(r['in_band'])}; {pct(r['delivered'])}; {r['rollouts_per_good']:.0f}; {r['cost_per_good']:.0f} ({c32:.0f})")
        rows.append([name, *cells])
    first = rule_posterior(band, prior["repository"], a.max_n, a.accept, a.edit, cut=a.accept, first=a.batch, step=a.batch)
    cells = []
    for e, (g, s) in EDITS.items():
        r = simulate_loop(rec, prior["repository"], band, target, g, s, tasks=a.tasks, first_table=first)
        c32 = (r["rollouts"] + 32 * r["edits"]) * r["rollouts_per_good"] / r["rollouts"]
        cells.append(f"{pct(r['in_band'])}; {pct(r['delivered'])}; {r['rollouts_per_good']:.0f}; {r['cost_per_good']:.0f} ({c32:.0f})")
    rows.append(["recommended, pool-fitted prior on first version", *cells])
    table(["rule", *(f"{e} edits (gain {g}, noise {s})" for e, (g, s) in EDITS.items())], rows)
    recname = f"{a.accept} / {a.edit}, max {a.max_n}"
    md += ["In-band share of accepted tasks by version (does error pile up?), recommended rule: " + "; ".join(
        f"{e}: first {pct(dump[key][recname]['loop_' + e]['in_band_first'])}, later {pct(dump[key][recname]['loop_' + e]['in_band_later'])}, "
        f"sixth {pct(dump[key][recname]['loop_' + e]['in_band_last'])}" for e in EDITS) + ".", ""]

    md += [f"### Decision table, band {band[0]}–{band[1]}", ""]
    rows = []
    for n in range(a.batch, a.max_n + 1, a.batch):
        row = rec[n, :n + 1]
        def span(x):
            q = np.flatnonzero(row == x)
            return "–" if not len(q) else f"{q[0]}" if len(q) == 1 else f"{q[0]} to {q[-1]}"
        below, above = np.flatnonzero(row == EASIER), np.flatnonzero(row == HARDER)
        rows.append([n, f"≤ {below[-1]}" if len(below) else "–", span(ACCEPT), f"≥ {above[0]}" if len(above) else "–"])
    md += ["Passes that end sampling; anything else means another batch (at the last row, everything outside accept is an edit).", ""]
    table(["rollouts", "make easier", "accept", "make harder"], rows)

# ---------- 4. real outcomes ----------
md += ["## 4. Check against real rollouts", "",
       "The rule runs on a task's real rollouts in random order, capped low so that some are left over, and accepts at the cap if P(in band) is at least 0.5. The prediction comes "
       "from pass rates fitted on other tasks. Held-back p(1−p) is unbiased.", ""]


def replay(outcomes, train, cap, label):
    pr = beta_prior(**fit_zoib(*train)[0])
    for band in BANDS:
        # the 0.8 threshold is rarely reachable this early, so lean to accept at the cap
        t = rule_posterior(band, None, cap, a.accept, a.edit, cut=0.5, first=a.batch, step=a.batch)
        cost, out = operate(t, pr.p)
        pred_acc = (pr.w * out[:, ACCEPT]).sum()
        if pred_acc == 0:  # this few rollouts can never accept in this band
            continue
        q = pr.w * out[:, ACCEPT] / max(pred_acc, 1e-300)
        spent, acc, hp, hl, reps = [], [], [], [], 20
        for y in outcomes:
            for _ in range(reps):
                y = rng.permutation(y)
                k = np.cumsum(y[:cap])
                m = next(i for i in range(1, cap + 1) if t[i, k[i - 1]] != SAMPLE)
                ok = t[m, k[m - 1]] == ACCEPT
                spent.append(m)
                acc.append(ok)
                h = y[cap:]
                hp.append(h.mean() if ok else np.nan)
                hl.append(h.mean() * (1 - h.mean()) * len(h) / (len(h) - 1) if ok else np.nan)
        # tasks, not replays, are the independent units
        M = lambda x: np.array(x, float).reshape(-1, reps)  # noqa: E731
        S, A, HP, HL = map(M, (spent, acc, hp, hl))
        def ratio(X):
            num, den = np.nansum(X, 1), A.sum(1)
            b = [num[i].sum() / den[i].sum() for i in rng.integers(0, len(num), (1000, len(num)))]
            return f"{num.sum() / den.sum():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
        def mean(X):
            x = X.mean(1)
            se = 1.96 * x.std(ddof=1) / len(x) ** .5
            return f"{x.mean():.3f} [{x.mean() - se:.3f}, {x.mean() + se:.3f}]"
        dump[f"replay {label} {band}"] = dict(pred_accept=float(pred_acc), real_accept=float(A.mean()))
        yield [label, f"{band[0]}–{band[1]}", len(outcomes), f"{(pr.w * cost).sum():.2f}", mean(S), f"{pred_acc:.3f}", mean(A),
               f"{(q * pr.p).sum():.3f}", ratio(HP), f"{(q * pr.p * (1 - pr.p)).sum():.3f}", ratio(HL)]


groups = {i: g.to_numpy() for i, g in meta.groupby("instance_id").resolved}
k, n = DATA["repository"]
rows = list(replay([y for y in groups.values() if len(y) >= 16], (k[n < 16], n[n < 16]), 12, "repository, ≥ 16 rollouts, max 12"))
kod = []
for part in (0, 1):
    with gzip.open(a.data / f"data/rl/r2_pool/rollouts_part{part}.jsonl.gz", "rt") as f:
        kod += [np.array(json.loads(line)["rewards"]).astype(int) for line in f]
half = rng.permutation(len(kod))
tr, te = half[: len(kod) // 2], half[len(kod) // 2:]
rows += list(replay([kod[i] for i in te], (np.array([kod[i].sum() for i in tr]), np.full(len(tr), 8)), 4, "KodCode, max 4"))
table(["pool", "band", "tasks", "rollouts: predicted", "real", "accepted: predicted", "real",
       "pass rate of accepted: predicted", "held-back", "p(1−p) of accepted: predicted", "held-back"], rows)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "report.md").write_text("\n".join(md))
(out / "budget.json").write_text(json.dumps(dump, indent=1))
print("\n".join(md))
