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
