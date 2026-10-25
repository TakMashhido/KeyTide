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


def debiased_profile(bits: np.ndarray, enrol=5, lag=PAIR_LAG, balance=0.10) -> dict:
    """Pair-debiased (von Neumann), dark-bit-masked responses of screened devices.

    A pair (j, j+lag) is eligible if the *other* devices' one-probabilities differ by at
    most `balance`; it is kept if both cells were constant over enrolment and differ, and
    its bit is the first cell. Entropy is measured by a leave-one-device-out template
    attack that predicts each kept bit from all other devices.
    """
    hd_t, ok = screen_devices(bits, enrol)
    w = bits[ok][:, :, REGION]
    dev, _, n = w.shape
    ref, stable = _enrol(w, enrol)
    a = np.flatnonzero((np.arange(n) // lag) % 2 == 0)
    a = a[a + lag < n]
    b = a + lag
    tot = ref.sum(0)
    ber, guess, count, val = [], [], [], []
    for d in range(dev):
        pa, pb = ((tot[c] - ref[d, c]) / (dev - 1) for c in (a, b))
        keep = (np.abs(pa - pb) <= balance) & stable[d, a] & stable[d, b] & (ref[d, a] != ref[d, b])
        x = ref[d, a[keep]]
        # likelihood-ratio guess of (1,0) versus (0,1) given the public keep flag
        g = pa[keep] * (1 - pb[keep]) > pb[keep] * (1 - pa[keep])
        guess.append((g == x).mean())
        ber.append((w[d, enrol:][:, a[keep]] != x).mean())
        count.append(int(keep.sum()))
        val.append(x.mean())
    ber, guess, count = map(np.array, (ber, guess, count))
    return dict(
        devices=len(bits),
        passed=int(ok.sum()),
        raw_ber=float((w[:, enrol:] != ref[:, None]).mean()),
        raw_h_min=float(-np.log2(np.maximum(ref.mean(0), 1 - ref.mean(0))).mean()),
        ones=float(np.mean(val)),
        ber_mean=float(ber.mean()),
        ber_worst=float(ber.max()),
        guess_mean=float(guess.mean()),
        guess_worst=float(guess.max()),
        h_min=float(-np.log2(max(guess.max(), 0.5))),
        bits_min=int(count.min()),
        bits_mean=float(count.mean()),
        ber=ber.tolist(),
        guess=guess.tolist(),
        bits=count.tolist(),
    )
