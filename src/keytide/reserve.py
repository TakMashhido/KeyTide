"""Key-reserve dynamics: starvation exponents, exact chains, PUF provisioning.

The credit of a block arrives only after the block has been served, so the pool must
hold a working balance w (demand of one block plus its closing tags). The usable
reserve is cap - w; an outage removes `fail` bits, a pass returns `gain` net bits.
Starvation is the usable reserve reaching zero.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import brentq


def lundberg(p: float, kappa: float) -> float:
    """Positive root of p e^t + (1-p) e^{-t(kappa-1)} = 1; 0 if the drift is not positive."""
    if p <= 0:
        return np.inf
    if (1 - p) * kappa <= 1:
        return 0.0
    f = lambda t: np.log(p * np.exp(t) + (1 - p) * np.exp(-t * (kappa - 1)))
    hi = np.log(1 / p)
    lo = hi
    while f(lo) >= 0:  # F<1 strictly between 0 and the root
        lo *= 0.5
        if lo < 1e-12:
            return 0.0
    return float(brentq(f, lo, hi + 1e-12, xtol=1e-13)) if f(hi) > 0 else float(hi)


def lundberg_floor(p: float, kappa: float) -> float:
    """Closed-form lower bound ln(1/p) + ln(1-(2p)^(kappa-1)) (valid if (2p)^(kappa-1)<=1/2)."""
    d = (2 * p) ** (kappa - 1)
    return float(np.log(1 / p) + np.log1p(-d)) if d <= 0.5 else 0.0


def mean_time_runs(p: float, r: int) -> float:
    """Mean number of blocks until r consecutive outages (one-shot refill)."""
    return float((1 - p**r) / ((1 - p) * p**r))
