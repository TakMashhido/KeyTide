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


def _first_passage(p_out, trans, r: int, up: int, dn: int = 1):
    """Mean time to starvation, for every (level, state).

    p_out[s] is the outage probability in large-scale state s and trans the state
    transition matrix. A pass adds `up` units (capped at r), an outage removes `dn`.
    States are eliminated without subtractions (GTH), so rare starvation stays accurate.
    """
    p_out = np.atleast_1d(np.asarray(p_out, float))
    q = np.atleast_2d(np.asarray(trans, float))
    k = len(p_out)
    n = k * r
    a = np.zeros((n, n + k))  # last k columns: starvation, by next large-scale state
    for s in range(k):
        for lev in range(1, r + 1):
            i = (lev - 1) * k + s
            lo = n if lev <= dn else (lev - dn - 1) * k
            a[i, lo : lo + k] += p_out[s] * q[s]
            hi = (min(r, lev + up) - 1) * k
            a[i, hi : hi + k] += (1 - p_out[s]) * q[s]
    t = np.ones(n)
    for i in range(n):  # exit mass is summed, never subtracted from one
        cols = i + 1 + np.flatnonzero(a[i, i + 1 :])
        out = a[i, cols].sum()
        a[i, cols] /= out
        t[i] /= out
        rows = i + 1 + np.flatnonzero(a[i + 1 :, i])
        a[np.ix_(rows, cols)] += np.outer(a[rows, i], a[i, cols])
        t[rows] += a[rows, i] * t[i]
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = t[i] + a[i, i + 1 : n] @ x[i + 1 :]
    return x.reshape(r, k)


def starvation_time(p_out, trans, r: int, up: int, start: int | None = None, dn: int = 1) -> float:
    """Mean blocks to starvation from `start` (default full), stationary large-scale state."""
    with np.errstate(all="ignore"):
        x = _first_passage(p_out, trans, r, up, dn)
    x = np.nan_to_num(x, nan=np.inf)  # beyond the floating-point range
    return float(stationary(trans) @ x[(start or r) - 1])


@njit(cache=True)
def _gth_stationary(a):
    """Stationary law of a stochastic matrix by state reduction (no subtractions)."""
    n = a.shape[0]
    band = 0  # elimination creates no entries outside the bandwidth
    for i in range(n):
        for k in range(n):
            if a[i, k] > 0:
                band = max(band, abs(i - k))
    for i in range(n - 1, 0, -1):
        lo = max(0, i - band)
        out = a[i, lo:i].sum()
        if out <= 0:  # lower states are transient (no positive drift): caller falls back
            return np.zeros(0)
        for k in range(lo, i):
            if a[k, i] > 0:
                f = a[k, i] = a[k, i] / out
                for m in range(lo, i):
                    if a[i, m] > 0:
                        a[k, m] += f * a[i, m]
    x = np.zeros(n)
    x[0] = 1.0
    for i in range(1, n):
        for k in range(max(0, i - band), i):
            x[i] += x[k] * a[k, i]
    return x / x.sum()


def unlock_rate(p_out, trans, ledger, ell: int, puf_bits: int, unit: int = 32) -> float:
    """Exact long-run PUF unlocks per block (on a lattice of `unit` bits, rounded pessimistically).

    Within a block the pool pays the demand and the tags before any credit arrives; each
    time it runs dry it is re-seeded with puf_bits and the block continues.
    """
    p_out = np.atleast_1d(np.asarray(p_out, float))
    q = np.atleast_2d(np.asarray(trans, float))
    k, n = len(p_out), ledger.cap // unit + 1
    up, seed = ell // unit, puf_bits // unit
    draw = [-(-(ledger.demand + a) // unit) for a in (ledger.pads_pass, ledger.pads_fail)]
    a = np.zeros((n * k, n * k))
    reward = np.zeros(n * k)
    for deficit in range(n):
        level = n - 1 - deficit
        for ok, prob in ((True, 1 - p_out), (False, p_out)):
            need = draw[0 if ok else 1]
            u = max(-(-(need - level) // seed), 0)
            new = min(n - 1, level + u * seed - need + (up if ok else 0))
            for s in range(k):
                i, c = deficit * k + s, (n - 1 - new) * k
                a[i, c : c + k] += prob[s] * q[s]
                reward[i] += prob[s] * u
    pi = _gth_stationary(a.copy())
    return float((pi if len(pi) else stationary(a)) @ reward)


def unlock_rate_mix(outcomes, trans, cap: int, puf_bits: int, unit: int = 32) -> float:
    """Exact long-run PUF unlocks per block when a block has several possible outcomes.

    outcomes: (probability per large-scale state, credit bits, draw bits) for each outcome.
    The draw (demand plus tags) is paid first; the credit arrives after the block. Credits
    are rounded down and draws up to the lattice, so the rate is pessimistic.
    """
    q = np.atleast_2d(np.asarray(trans, float))
    k, n, seed = len(q), cap // unit + 1, puf_bits // unit
    a = np.zeros((n * k, n * k))
    reward = np.zeros(n * k)
    for deficit in range(n):
        level = n - 1 - deficit
        for prob, credit, draw in outcomes:
            prob = np.broadcast_to(np.asarray(prob, float), (k,))
            need, up = -(-int(draw) // unit), int(credit) // unit
            u = max(-(-(need - level) // seed), 0)
            new = min(n - 1, level + u * seed - need + up)
            for s in range(k):
                if prob[s] > 0:
                    i, c = deficit * k + s, (n - 1 - new) * k
                    a[i, c : c + k] += prob[s] * q[s]
                    reward[i] += prob[s] * u
    pi = _gth_stationary(a.copy())
    return float((pi if len(pi) else stationary(a)) @ reward)


@njit(cache=True)
def simulate_unlocks(outages, cap, need_pass, need_fail, ell, puf_bits):
    """PUF unlocks along a boolean outage trace, with the same within-block accounting."""
    level, unlocks = cap, 0
    for o in outages:
        level -= need_fail if o else need_pass
        while level < 0:
            level += puf_bits
            unlocks += 1
        if not o:
            level = min(cap, level + ell)
    return unlocks


def starvation_prob(p: float, r: int, up: int, horizon: int) -> float:
    """Exact P(starvation within `horizon` blocks) for i.i.d. outages, from a full reserve."""
    m = np.zeros((r + 1, r + 1))
    m[0, 0] = 1
    for lev in range(1, r + 1):
        m[lev, lev - 1] += p
        m[lev, min(r, lev + up)] += 1 - p
    return float(np.linalg.matrix_power(m, horizon)[r, 0])


def stationary(q):
    q = np.atleast_2d(q)
    n = len(q)
    a = np.vstack([q.T - np.eye(n), np.ones(n)])
    return np.linalg.lstsq(a, np.r_[np.zeros(n), 1], rcond=None)[0]


def modulated_exponent(p_out, trans, kappa: float) -> float:
    """theta solving rho(Q diag(p e^t + (1-p) e^{-t(kappa-1)})) = 1 (Theorem 4)."""
    p = np.asarray(p_out, float)
    q = np.asarray(trans, float)
    lam = lambda t: np.log(
        np.abs(np.linalg.eigvals(q * (p * np.exp(t) + (1 - p) * np.exp(-t * (kappa - 1)))[:, None])).max()
    )
    hi = -np.log(max(np.max(np.diag(q) * p), 1e-300))
    lo = hi
    while lam(lo) >= 0:
        lo *= 0.7
        if lo < 1e-9:
            return 0.0
    return float(brentq(lam, lo, hi, xtol=1e-12)) if lam(hi) > 0 else hi


def bit_time(p_out, trans, cap: int, fail: int, gain: int, unit: int = 8, start: int | None = None) -> float:
    """Mean blocks to starvation for bit-valued steps on a lattice of `unit` bits.

    Capacity and gain are rounded down and the debit up, so the value is a lower bound.
    """
    if gain < unit:
        return 1.0 * cap / fail if gain <= 0 else bit_time(p_out, trans, cap, fail, gain, max(gain, 1), start)
    return starvation_time(
        p_out, trans, cap // unit, gain // unit, None if start is None else min(start, cap) // unit, -(-fail // unit)
    )


@njit(cache=True)
def simulate_pool(outages, cap, gain, fail, restart):
    """Number of starvations along a boolean outage trace; each re-seeds the pool to `restart` bits."""
    level, hits = cap, 0
    for o in outages:
        level = level - fail if o else min(cap, level + gain)
        if level <= 0:
            hits += 1
            level = min(cap, restart)
    return hits
