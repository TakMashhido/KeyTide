"""Checks of every closed form in the paper against independent computation."""

import numpy as np
import pytest

from keytide.fading import GammaGamma
from keytide.finitekey import Link, Security, Source, expected_counts, gain_threshold, key_at_gain, key_length, pulses_to_key
from keytide.reserve import (
    bit_time,
    lundberg,
    lundberg_floor,
    mean_time_runs,
    modulated_exponent,
    simulate_pool,
    simulate_unlocks,
    starvation_prob,
    starvation_time,
    unlock_rate,
)
from keytide.system import GATED, PER_MESSAGE, Ledger

GG = GammaGamma(2.80, 3.99)
SRC = Source((0.7, 0.2, 2e-4), (0.12, 0.56, 0.32), 0.63)
SEC, LINK = Security(), Link(3e-3, 5e-7, 0.01)


@pytest.mark.parametrize("m,g", [(1, 0.2), (2, 0.5), (6, 0.6), (12, 0.8), (4, 1.2)])
def test_gain_cdf_matches_monte_carlo(m, g):
    x = GG.sample(np.random.default_rng(m), (400_000, m)).mean(1)
    mc = (x < g).mean()
    assert abs(GG.cdf_mean(g, m) - mc) < 5 * np.sqrt(mc / len(x)) + 1e-6


@pytest.mark.parametrize("m", [1, 3, 12, 48])
@pytest.mark.parametrize("g", [0.01, 0.1, 0.4, 0.9])
def test_outage_bounds_hold(m, g):
    ln_f = np.log(GG.cdf_mean(g, m))
    assert ln_f <= GG.log_outage_bound(g, m) + 1e-3
    assert ln_f <= GG.log_chernoff(g, m) + 1e-3


def test_diversity_order_is_the_tail_slope():
    for m in (1, 2, 4):
        slope = np.log(GG.cdf_mean(2e-3, m) / GG.cdf_mean(1e-3, m)) / np.log(2)
        assert slope == pytest.approx(GG.b * m, rel=0.03)


def test_bahadur_rao_tightens_with_branches():
    err = [abs(GG.log_bahadur_rao(0.4, m) - np.log(GG.cdf_mean(0.4, m))) for m in (4, 16, 64)]
    assert err[0] > err[1] > err[2] and err[2] < 0.015  # about 1% at M = 64


def test_key_length_monotone_in_gain_and_threshold_consistent():
    k = [float(key_at_gain(SRC, SEC, LINK, 1e8, g)) for g in np.linspace(0.2, 3, 30)]
    assert all(b >= a for a, b in zip(k, k[1:], strict=False))
    g = gain_threshold(SRC, SEC, LINK, 2e8, 2048)
    assert float(key_at_gain(SRC, SEC, LINK, 2e8, g)) == pytest.approx(2048, abs=0.1)
    # signal-dominated scaling g_th = N*/N (Corollary 1)
    assert g == pytest.approx(pulses_to_key(SRC, SEC, LINK, 2048) / 2e8, rel=0.05)  # dark counts do not scale with G


def test_no_key_from_noise_only():
    c = expected_counts(SRC, Link(1e-9, 1e-4, 0.01), 1e9)
    assert float(key_length(SRC, SEC, *c)) == 0


@pytest.mark.parametrize("p", [0.3, 0.1, 1e-2, 1e-4])
@pytest.mark.parametrize("up", [1, 3, 9])
def test_starvation_sandwich(p, up):
    r, k, kappa = 6, 200, up + 1
    th = lundberg(p, kappa)
    if th == 0:
        pytest.skip("no positive drift")
    exact = starvation_prob(p, r, up, k)
    assert 1 - (1 - p**r) ** (k // r) <= exact * (1 + 1e-9)
    assert exact <= k * np.exp(-th * r) * (1 + 1e-9)
    assert lundberg_floor(p, kappa) <= th + 1e-9 <= np.log(1 / p) + 2e-9
    assert starvation_time(p, 1.0, r, up) >= 0.5 * np.exp(th * r)


def test_one_shot_refill_equals_run_formula_deep_in_the_tail():
    assert starvation_time(1e-4, 1.0, 6, 20) == pytest.approx(mean_time_runs(1e-4, 6), rel=1e-9)


def test_chain_matches_ledger_simulation():
    rng = np.random.default_rng(0)
    o = rng.random(2_000_000) < 0.2
    hits = simulate_pool(o, 4096, 512, 1024, 4096)
    assert bit_time(0.2, 1.0, 4096, 1024, 512) == pytest.approx(len(o) / hits, rel=0.05)


@pytest.mark.parametrize("pads", [GATED, PER_MESSAGE])
def test_unlock_rate_matches_modulated_simulation(pads):
    rng = np.random.default_rng(1)
    p, q, n = np.array([0.05, 1.0]), np.array([[0.98, 0.02], [0.4, 0.6]]), 1_500_000
    u, s, o = rng.random((n, 2)), 0, np.empty(n, bool)
    for i in range(n):
        o[i] = u[i, 0] < p[s]
        s = int(u[i, 1] >= q[s, 0])
    led = Ledger(960, *pads, 8192)
    sim = simulate_unlocks(o, led.cap, led.demand + led.pads_pass, led.demand + led.pads_fail, 2048, 1792) / n
    assert unlock_rate(p, q, led, 2048, 1792, unit=64) == pytest.approx(sim, rel=0.04)


def test_blockage_ceiling():
    q = np.array([[0.9998, 0.0002], [0.3, 0.7]])
    th = [modulated_exponent([p, 1.0], q, 2.5) for p in (1e-1, 1e-3, 1e-6)]
    assert th[0] <= th[1] <= th[2] <= -np.log(0.7) + 1e-9
    slope = np.log(starvation_time([1e-3, 1.0], q, 60, 3, dn=2) / starvation_time([1e-3, 1.0], q, 40, 3, dn=2)) / 10
    assert slope == pytest.approx(modulated_exponent([1e-3, 1.0], q, 2.5), rel=0.01)
