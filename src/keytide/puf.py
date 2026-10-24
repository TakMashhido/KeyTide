"""SRAM-PUF reserve: measured statistics, dark-bit masking, code-offset sizing.

Dataset: Vinagrero et al., Scientific Data 10, 333 (2023), doi:10.5281/zenodo.7529513.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

DATA = Path(os.environ.get("KEYTIDE_DATA", Path.home() / ".cache/keytide/data"))


def load_sram(cache: bool = True) -> np.ndarray:
    """Boolean array [device, week, bit]; devices with incomplete readouts are dropped."""
    npz = DATA / "sram_bits.npz"
    if npz.exists():
        z = np.load(npz)
        return np.unpackbits(z["packed"], axis=-1)
    df = pd.read_csv(DATA / "crps.csv")
    df["created_at"] = pd.to_datetime(df["created_at"])
    out = []
    for _, dev in df.groupby("uid"):
        weeks = []
        for _, snap in dev.groupby("created_at"):
            snap = snap.drop_duplicates("address").sort_values("address", key=lambda a: a.map(lambda x: int(x, 16)))
            if len(snap) == 160:
                weeks.append(np.concatenate([np.fromstring(s, dtype=np.uint8, sep=",") for s in snap["data"]]))
        if len(weeks) >= 9:
            out.append(np.stack(weeks[:9]))
    packed = np.stack(out)
    if cache:
        np.savez_compressed(npz, packed=packed)
    return np.unpackbits(packed, axis=-1)


def bch_table(n_log: int = 10):
    """(n, k, t) of primitive narrow-sense binary BCH codes of length 2^n_log - 1."""
    n = 2**n_log - 1
    seen, k, rows = set(), n, []
    for t in range(1, n // 2):
        c = 2 * t - 1
        if c not in seen:
            coset, x = set(), c
            while x not in coset:
                coset.add(x)
                x = 2 * x % n
            seen |= coset
            k -= len(coset)
        if k <= 0:
            break
        rows.append((n, k, t))
    return rows


def reserve_design(ber: float, h_min: float, eps_fe=1e-12, frr=1e-6, blocks=4, n_log=10):
    """Best code-offset design over `blocks` BCH words.

    Returns dict(k, t, ell, cells, frr): ell bits extracted per unlock at the given
    failure rate, charging the full sketch leakage n-k and the leftover-hash penalty.
    """
    best = None
    for n, k, t in bch_table(n_log):
        fail = 1 - binom.cdf(t, n, ber) ** blocks
        if fail > frr:
            continue
        ell = int(blocks * (h_min * n - (n - k)) - 2 * np.log2(1 / eps_fe) + 2)
        if ell > 0 and (best is None or ell > best["ell"]):
            best = dict(n=n, k=k, t=t, ell=ell, cells=blocks * n, frr=float(fail))
    return best


PAIR_LAG = 64  # same bit of the next equally-biased 32-bit word on this SRAM layout
REGION = slice(2 * 32768, 19 * 32768)  # 68 kB free of firmware data (inter-device HD is flat here)
SCREEN_HD = 0.10  # enrolment test, placed in the gap of the measured template distances


def _enrol(bits, enrol):
    ones = bits[:, :enrol].sum(1)
    return ones > enrol / 2, (ones == 0) | (ones == enrol)


def screen_devices(bits: np.ndarray, enrol=5) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each device from the majority template of all others; keep if >= SCREEN_HD."""
    ref, _ = _enrol(bits[:, :, REGION], enrol)
    tot = ref.sum(0)
    others = (tot[None] - ref) > (len(ref) - 1) / 2
    hd = (ref ^ others).mean(1)
    return hd, hd >= SCREEN_HD
