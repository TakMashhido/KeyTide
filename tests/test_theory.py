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
