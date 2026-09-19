"""Finite-key decoy-state BB84 (Lim et al., PRA 89, 022307, Eqs. (1)-(5)).

Counts are block totals. The bound uses only counts, so it holds for any fading.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize


def h2(x):
    x = np.clip(x, 1e-300, 1 - 1e-16)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


@dataclass(frozen=True)
class Source:
    mu: tuple[float, float, float] = (0.5, 0.15, 2e-4)
    p: tuple[float, float, float] = (0.6, 0.3, 0.1)
    qx: float = 0.85  # key-basis probability (both parties)


@dataclass(frozen=True)
class Security:
    eps_sec: float = 1e-10
    eps_cor: float = 1e-12
    f_ec: float = 1.20


@dataclass(frozen=True)
class Link:
    eta: float  # mean end-to-end transmittance incl. detectors (sum over receive apertures)
    y0: float = 1e-6  # background + dark click probability per gate
    e_mis: float = 0.01


def click_error(link: Link, mu, g):
    """Per-gate click and error-click probability at intensity mu and block gain g."""
    s = -np.expm1(-np.asarray(mu) * link.eta * g)
    q = link.y0 + (1 - link.y0) * s
    return q, 0.5 * link.y0 + link.e_mis * (1 - link.y0) * s


def expected_counts(src: Source, link: Link, n_pulses, g=1.0):
    """Expected (n_X, m_X, n_Z, m_Z), each with a trailing intensity axis of length 3."""
    g = np.asarray(g, float)[..., None]
    q, e = click_error(link, np.array(src.mu), g)
    w = np.asarray(n_pulses, float)[..., None] * np.array(src.p)
    x, z = src.qx**2, (1 - src.qx) ** 2
    return w * x * q, w * x * e, w * z * q, w * z * e


def key_length(src: Source, sec: Security, nx, mx, nz, mz):
    """Secret-key length (bits, >= 0) extractable from observed block counts."""
    mu = np.array(src.mu)
    p = np.array(src.p)
    m1, m2, m3 = mu
    w = np.exp(mu) / p
    log_term = np.log(21 / sec.eps_sec)
    tau0 = (p * np.exp(-mu)).sum()
    tau1 = (p * np.exp(-mu) * mu).sum()

    def pm(n):
        d = np.sqrt(n.sum(-1, keepdims=True) / 2 * log_term)
        return np.maximum(w * (n - d), 0), w * (n + d)

    def singles(n):
        lo, up = pm(n)
        s0 = np.maximum(tau0 * (m2 * lo[..., 2] - m3 * up[..., 1]) / (m2 - m3), 0)
        s1 = tau1 * m1 * (lo[..., 1] - up[..., 2] - (m2**2 - m3**2) / m1**2 * (up[..., 0] - s0 / tau0))
        return s0, np.maximum(s1 / (m1 * (m2 - m3) - m2**2 + m3**2), 0)

    nx, mx, nz, mz = (np.asarray(v, float) for v in (nx, mx, nz, mz))
    sx0, sx1 = singles(nx)
    _, sz1 = singles(nz)
    lo, up = pm(mz)
    vz1 = np.maximum(tau1 * (up[..., 1] - lo[..., 2]) / (m2 - m3), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sz1 > 0, vz1 / np.maximum(sz1, 1e-9), 0.5)
        r = np.clip(r, 1e-12, 0.5)
        c, d = np.maximum(sz1, 1e-9), np.maximum(sx1, 1e-9)
        arg = (c + d) / (c * d * (1 - r) * r) * 21**2 / sec.eps_sec**2
        gam = np.sqrt((c + d) * (1 - r) * r / (c * d * np.log(2)) * np.log2(arg))
    phi = np.minimum(r + gam, 0.5)
    n = nx.sum(-1)
    e_obs = np.where(n > 0, mx.sum(-1) / np.maximum(n, 1), 0.5)
    leak = sec.f_ec * n * h2(np.minimum(e_obs, 0.5))
    ell = sx0 + sx1 * (1 - h2(phi)) - leak - 6 * np.log2(21 / sec.eps_sec) - np.log2(2 / sec.eps_cor)
    return np.maximum(np.where((sx1 > 1) & (sz1 > 1), ell, 0), 0)


def key_at_gain(src, sec, link, n_pulses, g=1.0):
    return key_length(src, sec, *expected_counts(src, link, n_pulses, g))


def gain_threshold(src, sec, link, n_pulses, ell_target) -> float:
    """Smallest block gain at which expected counts yield ell_target bits."""
    f = lambda lg: float(key_at_gain(src, sec, link, n_pulses, np.exp(lg))) - ell_target
    if f(np.log(50)) < 0:
        return np.inf
    return float(np.exp(brentq(f, np.log(1e-4), np.log(50), xtol=1e-10)))


def pulses_to_key(src, sec, link, ell_target, g=1.0) -> float:
    """N*: pulses needed for ell_target bits at gain g (inf if unattainable)."""
    f = lambda ln: float(key_at_gain(src, sec, link, np.exp(ln), g)) - ell_target
    if f(np.log(1e13)) < 0:
        return np.inf
    return float(np.exp(brentq(f, np.log(1e3), np.log(1e13), xtol=1e-9)))


def _unpack(v):
    s = lambda t: 1 / (1 + np.exp(-t))
    m1 = 0.1 + 0.9 * s(v[0])
    m2 = 2e-3 + (0.95 * m1 - 2e-3) * s(v[1])
    p1 = 0.02 + 0.96 * s(v[2])
    p2 = (0.98 - p1) * s(v[3]) + 0.01
    return Source((m1, m2, 2e-4), (p1, p2, 1 - p1 - p2), 0.5 + 0.49 * s(v[4]))


def _search(cost, starts):
    best = min(
        (minimize(cost, x0, method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-4, fatol=1e-9)) for x0 in starts),
        key=lambda r: r.fun,
    )
    return _unpack(best.x)


_STARTS = [np.array(s, float) for s in ([0, -1, 0.5, 0.5, 1.0], [0.5, -0.5, 1.5, 0.3, 2.0], [-0.5, -1.5, -0.5, 0.5, 0.5])]


def cached_source(kind: str, sec: Security, link: Link, value: float) -> Source:
    """Disk-cached optimiser result (kind: 'min_pulses' or 'max_rate')."""
    key = json.dumps([kind, asdict(sec), {k: float(f"{v:.10g}") for k, v in asdict(link).items()}, float(value)])
    root = Path(os.environ.get("KEYTIDE_CACHE", Path.home() / ".cache/keytide")) / "sources"
    f = root / (hashlib.sha256(key.encode()).hexdigest()[:20] + ".json")
    if f.exists():
        mu, p, qx = json.loads(f.read_text())
        return Source(tuple(mu), tuple(p), qx)
    src = {"min_pulses": source_min_pulses, "max_rate": source_max_rate}[kind](sec, link, value)
    root.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}")
    tmp.write_text(json.dumps([list(map(float, src.mu)), list(map(float, src.p)), float(src.qx)]))
    tmp.replace(f)
    return src


def source_min_pulses(sec, link, ell_target) -> Source:
    """Outage-optimal source: minimises N*, i.e. maximises the fading margin."""

    def cost(v):
        n = pulses_to_key(_unpack(v), sec, link, ell_target)
        return np.log(n) if np.isfinite(n) else 60.0

    return _search(cost, _STARTS)


def source_max_rate(sec, link, n_pulses) -> Source:
    """Conventional source: maximises key length at the mean gain."""

    def cost(v):
        src = _unpack(v)
        k = float(key_at_gain(src, sec, link, n_pulses))
        # infeasible points are ranked by how many pulses they would need
        return -k / n_pulses if k > 0 else 1.0 + np.log(min(pulses_to_key(src, sec, link, 1.0), 1e13) / n_pulses)

    return _search(cost, _STARTS)


def with_link(link: Link, **kw) -> Link:
    return replace(link, **kw)


def shot_noise_gain_std(src, sec, link, n_pulses, g_th) -> float:
    """Std of the gain-equivalent counting noise at the threshold (delta method).

    ell(counts) fluctuates at fixed gain; dividing its std by d ell/d g expresses the
    fluctuation as a random shift of the threshold (Eq. (9) of the paper).
    """
    nx, mx, nz, mz = (np.array(v, float) for v in expected_counts(src, link, n_pulses, g_th))
    cls = [nx - mx, mx, nz - mz, mz]  # independent Poisson classes
    ell = lambda c: float(key_length(src, sec, c[0] + c[1], c[1], c[2] + c[3], c[3]))
    var = 0.0
    for i in range(4):
        for k in range(3):
            h = max(0.5 * np.sqrt(cls[i][k]), 0.5)
            up, dn = [c.copy() for c in cls], [c.copy() for c in cls]
            up[i][k] += h
            dn[i][k] = max(dn[i][k] - h, 0)
            slope = (ell(up) - ell(dn)) / (up[i][k] - dn[i][k])
            var += slope**2 * cls[i][k]
    dg = 0.01 * g_th
    dell = float(key_at_gain(src, sec, link, n_pulses, g_th + dg) - key_at_gain(src, sec, link, n_pulses, g_th - dg))
    return float(np.sqrt(var) / (dell / (2 * dg)))
