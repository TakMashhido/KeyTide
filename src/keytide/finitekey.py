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
