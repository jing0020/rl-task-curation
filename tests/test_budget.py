import numpy as np
import pytest

from dv.budget import (ACCEPT, EASIER, HARDER, SAMPLE, beta_prior, decide, evaluate, fit_zoib, operate,
                       rule_fixed, rule_posterior)

BANDS = [(0.15, 0.35), (0.25, 0.75)]


@pytest.mark.parametrize("band", BANDS)
def test_decide_matches_simulated_table(band):
    t = rule_posterior(band, None, 96, 0.8, 0.2, cut=0.8)
    name = {ACCEPT: "in", EASIER: "below", HARDER: "above", SAMPLE: "more"}
    for n in range(4, 97, 4):
        for k in range(n + 1):
            d = decide(k, n, *band)
            if d == "undecided":
                assert n == 96 and t[n, k] in (EASIER, HARDER)
            else:
                assert d == name[t[n, k]]


@pytest.mark.parametrize("band", BANDS)
def test_exact_rates_match_monte_carlo(band):
    t = rule_posterior(band, None, 32, 0.8, 0.2, cut=0.8)
    rng = np.random.default_rng(0)
    cost, out = operate(t, [0.3])
    assert out.sum() == pytest.approx(1)
    spent, acc = [], []
    for _ in range(20000):
        k = 0
        for n in range(1, 33):
            k += rng.random() < 0.3
            if t[n, k] != SAMPLE:
                break
        spent.append(n)
        acc.append(t[n, k] == ACCEPT)
    assert np.mean(spent) == pytest.approx(cost[0], abs=0.25)
    assert np.mean(acc) == pytest.approx(out[0, ACCEPT], abs=0.012)


def test_flat_prior_closed_form_matches_grid():
    a, b = (rule_posterior((0.15, 0.35), p, 32, 0.8, 0.2) for p in (None, beta_prior()))
    for n in range(4, 33, 4):
        assert (a[n, :n + 1] == b[n, :n + 1]).all()


def test_accepted_tasks_meet_threshold_when_prior_is_right():
    t = rule_posterior((0.15, 0.35), None, 96, 0.8, 0.2, cut=0.8)
    assert evaluate(t, beta_prior(), (0.15, 0.35))["wrong_accept"] <= 0.2


def test_fixed_rule_includes_band_edges():
    t = rule_fixed(4, (0.25, 0.75))
    assert list(t[4]) == [EASIER, ACCEPT, ACCEPT, ACCEPT, HARDER]


def test_fit_recovers_known_mix():
    rng = np.random.default_rng(0)
    p = np.where(rng.random(8000) < 0.3, 0.0, rng.beta(2, 2, 8000))
    z, _ = fit_zoib(rng.binomial(20, p), np.full(8000, 20))
    assert z["p0"] == pytest.approx(0.3, abs=0.03)
    assert z["a"] == pytest.approx(2, abs=0.3)
