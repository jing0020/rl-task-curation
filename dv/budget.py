"""Rollout budget rules for a task-tuning loop (docs/rollout_budget.md).

After each batch of rollouts on a task the loop must ACCEPT the task, EDIT it
(make it easier or harder), or SAMPLE more. `decide` is the recommended rule.
For simulation every rule compiles to a table `action[n, k]` (n rollouts so far,
k passes), so its cost and error rates on one version of a task are computed
exactly for any true pass rate. Only `simulate_loop` uses random numbers.

`python -m dv.budget 3 12` prints the decision after 3 passes in 12 rollouts, for
the chosen target band 0.25-0.75 (`--band` changes it).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, betaln, gammaln, expit, logit
from scipy.stats import beta as beta_dist

SAMPLE, ACCEPT, EASIER, HARDER = 0, 1, 2, 3


def decide(passes, n, lo, hi, max_n=96, accept=0.8, edit=0.2):
    """The recommended rule, to be called after every batch of 4 rollouts.

    With a flat prior on the task's pass rate, returns
      "in"         P(lo <= pass rate <= hi) is at least `accept`: keep the task
      "below"      that probability is at most `edit`, and the task is too hard
      "above"      the same, and the task is too easy
      "more"       run another batch
      "undecided"  `max_n` reached without an answer: edit the task
    Count only rollouts the agent really attempted; drop infrastructure errors.
    """
    if not (0 <= passes <= n and 0 <= lo < hi <= 1):
        raise ValueError(f"need 0 <= passes <= n and 0 <= lo < hi <= 1, got {passes}/{n}, ({lo}, {hi})")
    below, upto = (float(betainc(passes + 1, n - passes + 1, x)) for x in (lo, hi))
    inside, above = upto - below, 1 - upto
    if inside >= accept:
        return "in"
    if inside <= edit:
        return "below" if below >= above else "above"
    return "more" if n < max_n else "undecided"


# ---------- distributions of true pass rates ----------

@dataclass
class Prior:
    """Weights `w` on a grid of true pass rates `p`."""
    p: np.ndarray
    w: np.ndarray

    def in_band(self, band):
        return (self.p >= band[0]) & (self.p <= band[1])


def _log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def beta_prior(a=1.0, b=1.0, p0=0.0, p1=0.0, m=1000):
    """Beta(a, b) with extra mass p0 at exactly 0 and p1 at exactly 1.
    Grid points are cell midpoints, so they never sit on a band edge like 0.25."""
    edges = np.linspace(0, 1, m + 1)
    w = np.diff(beta_dist.cdf(edges, a, b)) * (1 - p0 - p1)
    p = np.concatenate([[0.0], (edges[:-1] + edges[1:]) / 2, [1.0]])
    return Prior(p, np.concatenate([[p0], w, [p1]]))


def fit_zoib(k, n):
    """Maximum-likelihood zero-and-one-inflated beta-binomial.
    Returns (dict of parameters, log likelihood)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    lc = _log_choose(n, k)

    def unpack(x):
        e = np.exp(np.array([x[0], x[1], 0.0]) - max(x[0], x[1], 0.0))
        e /= e.sum()
        return np.exp(x[2]), np.exp(x[3]), e[0], e[1]

    def nll(x):
        a, b, p0, p1 = unpack(x)
        f = (1 - p0 - p1) * np.exp(lc + betaln(k + a, n - k + b) - betaln(a, b))
        return -np.log(f + p0 * (k == 0) + p1 * (k == n) + 1e-300).sum()

    best = min((minimize(nll, x0, method="L-BFGS-B", bounds=[(-12, 6)] * 2 + [(-5, 5)] * 2)
                for x0 in ([-1, -1, 0, 0], [-3, -3, -1, -1], [0, 0, .5, .5])), key=lambda r: r.fun)
    a, b, p0, p1 = unpack(best.x)
    return dict(a=float(a), b=float(b), p0=float(p0), p1=float(p1)), -float(best.fun)


def fit_npmle(k, n, m=400, iters=3000):
    """Nonparametric maximum likelihood on a grid (EM). Its likelihood is an
    upper bound for any other mixing distribution, so it checks the fit above."""
    g = beta_prior(m=m).p
    pairs, c = np.unique(np.c_[k, n], axis=0, return_counts=True)
    kk, nn = pairs[:, :1].astype(float), pairs[:, 1:].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.exp(_log_choose(nn, kk)) * g ** kk * (1 - g) ** (nn - kk)
    w = np.full(len(g), 1 / len(g))
    for _ in range(iters):
        r = L * w
        w = (c[:, None] * r / r.sum(1, keepdims=True)).sum(0) / c.sum()
    return Prior(g, w), float((c * np.log(L @ w)).sum())


# ---------- posteriors ----------

def posterior(prior, cap):
    """Posterior weight of every grid point, for every (n, k)."""
    p = prior.p
    n = np.arange(cap + 1)[:, None, None]
    k = np.arange(cap + 1)[None, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        lik = np.where(k <= n, p ** k * (1 - p) ** np.maximum(n - k, 0), 0.0)
    joint = lik * prior.w
    return joint / np.maximum(joint.sum(-1, keepdims=True), 1e-300)


def band_probs(prior, band, cap):
    """P(below), P(in band), P(above) and the posterior mean for every (n, k).
    `prior=None` means a flat prior, which has a closed form."""
    if prior is None:
        n = np.arange(cap + 1)[:, None]
        k = np.minimum(np.arange(cap + 1)[None, :], n)
        lo, hi = (betainc(k + 1, n - k + 1, x) for x in band)
        return lo, hi - lo, 1 - hi, (k + 1) / (n + 2)
    post = posterior(prior, cap)
    inb = prior.in_band(band)
    lo, hi = prior.p < band[0], prior.p > band[1]
    return post[..., lo].sum(-1), post[..., inb].sum(-1), post[..., hi].sum(-1), post @ prior.p


# ---------- rules: each returns an action table of shape (cap + 1, cap + 1) ----------

def _direction(below, above):
    return np.where(below >= above, EASIER, HARDER)


def _looks(cap, first, step):
    """Rollout counts at which the loop decides; the cap is always one."""
    return sorted({n for n in range(first, cap, step)} | {cap})


def rule_fixed(n, band):
    """Run n rollouts, accept if the observed rate is in the band."""
    t = np.zeros((n + 1, n + 1), int)
    k = np.arange(n + 1)
    r = k / n
    eps = 1e-9
    t[n] = np.where(r < band[0] - eps, EASIER, np.where(r > band[1] + eps, HARDER, ACCEPT))
    return t


def rule_posterior(band, prior, cap, accept, edit, cut=0.5, first=4, step=4):
    """Sequential: accept once P(in band) >= accept, edit once it is <= edit;
    at the cap accept if it is >= cut."""
    below, inb, above, _ = band_probs(prior, band, cap)
    d = _direction(below, above)
    t = np.zeros((cap + 1, cap + 1), int)
    for n in _looks(cap, first, step):
        t[n] = np.where(inb[n] >= accept, ACCEPT, np.where(inb[n] <= edit, d[n], SAMPLE))
    t[cap] = np.where(inb[cap] >= cut, ACCEPT, d[cap])
    return t


def rule_interval(band, cap, z=1.645, first=4, step=4):
    """Sequential Wilson interval: accept when it lies inside the band, edit when
    it lies outside; at the cap accept if the observed rate is in the band."""
    n = np.maximum(np.arange(cap + 1)[:, None], 1)
    k = np.minimum(np.arange(cap + 1)[None, :], n)
    r = k / n
    mid = (r + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * np.sqrt(r * (1 - r) / n + z * z / (4 * n * n))
    lo, hi = mid - half, mid + half
    t = np.zeros((cap + 1, cap + 1), int)
    for m in _looks(cap, first, step):
        t[m] = np.where(hi[m] < band[0], EASIER, np.where(lo[m] > band[1], HARDER,
                        np.where((lo[m] >= band[0]) & (hi[m] <= band[1]), ACCEPT, SAMPLE)))
    t[cap] = rule_fixed(cap, band)[cap]
    return t


# ---------- exact operating characteristics ----------

def operate(table, p):
    """For each true pass rate in `p`: expected rollouts and the probability of
    each final action."""
    p = np.asarray(p, float)
    cap = len(table) - 1
    reach = np.zeros((len(p), cap + 1))
    reach[:, 0] = 1.0
    cost = np.zeros(len(p))
    out = np.zeros((len(p), 4))
    for n in range(1, cap + 1):
        cost += reach.sum(1)
        new = reach * (1 - p)[:, None]
        new[:, 1:] += reach[:, :-1] * p[:, None]
        for a in (ACCEPT, EASIER, HARDER):
            hit = table[n] == a
            out[:, a] += new[:, hit].sum(1)
        reach = np.where(table[n] == SAMPLE, new, 0.0)
    return cost, out


def evaluate(table, prior, band, margin=0.05):
    """Averages of `operate` over a distribution of true pass rates."""
    p, w = prior.p, prior.w
    cost, out = operate(table, p)
    inb = prior.in_band(band)
    acc = out[:, ACCEPT]
    far = (p < band[0] - margin) | (p > band[1] + margin)
    wrong_way = np.where(p < band[0], out[:, HARDER], np.where(p > band[1], out[:, EASIER], 0.0))
    A = max((w * acc).sum(), 1e-300)
    I = max((w * inb).sum(), 1e-300)
    return dict(
        rollouts=float((w * cost).sum()),
        rollouts_in_band=float((w * cost * inb).sum() / I),
        accepted=float((w * acc).sum()),
        wrong_accept=float((w * acc * ~inb).sum() / A),        # share of accepted tasks out of band
        far_accept=float((w * acc * far).sum() / A),            # ... by more than `margin`
        wrong_edit=float((w * inb * (1 - acc)).sum() / I),      # share of in-band tasks sent to editing
        wrong_way=float((w * wrong_way).sum()),                 # share of all tasks edited the wrong way
        rollouts_per_good=float((w * cost).sum() / max((w * acc * inb).sum(), 1e-300)),
        learnability=float((w * acc * p * (1 - p)).sum() / A),
    )


# ---------- the whole tuning loop ----------

def simulate_loop(table, prior, band, target, gain, noise, edit_cost=8, rounds=6, tasks=40000,
                  seed=0, first_table=None):
    """Monte Carlo of measure -> edit -> remeasure from scratch, until a version is
    accepted or `rounds` versions have been measured (then the task is dropped).

    ASSUMED edit model (no edit data exists yet): the editor sees the measured
    rate and asks for the logit shift that would reach `target`; the task moves by
    `gain` times that shift plus Gaussian noise of sd `noise`, in logits.
    `edit_cost` is the price of one edit in rollouts."""
    rng = np.random.default_rng(seed)
    p = rng.choice(prior.p, tasks, p=prior.w / prior.w.sum())
    live = np.arange(tasks)
    rolls = edits = 0
    done_p, done_round = [], []
    for r in range(rounds):
        t = first_table if r == 0 and first_table is not None else table
        k, n = np.zeros(len(live), int), np.zeros(len(live), int)
        act = np.zeros(len(live), int)
        for m in range(1, len(t)):
            go = act == SAMPLE
            k[go] += rng.random(go.sum()) < p[live[go]]
            n[go] = m
            act[go] = t[m, k[go]]
        rolls += n.sum()
        ok = act == ACCEPT
        done_p.append(p[live[ok]])
        done_round.append(np.full(ok.sum(), r))
        live, k, n = live[~ok], k[~ok], n[~ok]
        if r < rounds - 1:
            edits += len(live)
            ask = logit(target) - logit((k + 0.5) / (n + 1))
            p[live] = expit(logit(np.clip(p[live], 0.01, 0.99)) + gain * ask + rng.normal(0, noise, len(live)))
    q, rd = np.concatenate(done_p), np.concatenate(done_round)
    if not len(q):
        raise ValueError("the rule accepted no task")
    good = (q >= band[0]) & (q <= band[1])
    far = (q < band[0] - 0.05) | (q > band[1] + 0.05)
    return dict(delivered=len(q) / tasks, in_band=good.mean(), far=far.mean(),
                rollouts=rolls / tasks, edits=edits / tasks,
                cost_per_good=(rolls + edit_cost * edits) / max(good.sum(), 1),
                rollouts_per_good=rolls / max(good.sum(), 1),
                learnability=(q * (1 - q)).mean(),
                in_band_first=good[rd == 0].mean(), in_band_later=good[rd > 0].mean(),
                in_band_last=good[rd == rounds - 1].mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Decide what to do with a task after some rollouts.")
    ap.add_argument("passes", type=int)
    ap.add_argument("rollouts", type=int)
    ap.add_argument("--band", type=float, nargs=2, default=(0.25, 0.75))
    ap.add_argument("--max-n", type=int, default=96)
    c = ap.parse_args()
    print(decide(c.passes, c.rollouts, *c.band, max_n=c.max_n))
