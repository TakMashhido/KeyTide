"""Photon-number-resolved Monte Carlo: checks the finite-key bounds against ground truth."""

from __future__ import annotations

import numpy as np

from .finitekey import key_length


def labelled_blocks(design, rng, blocks: int, n_max: int = 6):
    """Counts split by emitted photon number n (0..n_max, last bin pools the rest).

    Returns observed (n_X, m_X, n_Z, m_Z) and the true single-photon count, vacuum count
    and single-photon phase-error count of the key basis.
    """
    d = design
    g = d.slot_gains(rng, blocks)
    mu, p = np.array(d.source.mu), np.array(d.source.p)
    n = np.arange(n_max + 1)
    fact = np.cumprod(np.r_[1, np.arange(1, n_max + 1)])
    pn = np.exp(-mu)[:, None] * mu[:, None] ** n / fact
    pn[:, -1] = 1 - pn[:, :-1].sum(1)
    eta = np.minimum(d.link.eta * g, 1)[..., None]
    s = (1 - (1 - eta) ** n).mean((1, 2))  # block-average n-photon signal yield
    y0, e = d.link.y0, d.link.e_mis
    ok, bad = 0.5 * y0 + (1 - e) * (1 - y0) * s, 0.5 * y0 + e * (1 - y0) * s
    w = d.pulses * p[:, None] * pn
    qx = d.source.qx
    draw = lambda y, b: rng.poisson(w[None] * b * y[:, None, :])
    x_ok, x_bad = draw(ok, qx**2), draw(bad, qx**2)
    z_ok, z_bad = draw(ok, (1 - qx) ** 2), draw(bad, (1 - qx) ** 2)
    nx, nz = x_ok + x_bad, z_ok + z_bad
    s1 = nx[..., 1].sum(1)
    e1 = bad[:, 1] / (ok[:, 1] + bad[:, 1])  # basis-independent single-photon error rate
    c1 = rng.binomial(s1, e1)
    obs = (nx.sum(-1), x_bad.sum(-1), nz.sum(-1), z_bad.sum(-1))
    return obs, nx[..., 0].sum(1), s1, c1


def ideal_length(design, obs, s0, s1, c1):
    """Key length if vacuum, single-photon and phase-error counts were known exactly."""
    from .finitekey import h2

    sec = design.sc.sec
    n, m = obs[0].sum(-1), obs[1].sum(-1)
    pen = 6 * np.log2(21 / sec.eps_sec) + np.log2(2 / sec.eps_cor)
    return s0 + s1 * (1 - h2(np.minimum(c1 / np.maximum(s1, 1), 0.5))) - sec.f_ec * n * h2(m / n) - pen


def bound_length(design, obs):
    return key_length(design.source, design.sc.sec, *obs)
