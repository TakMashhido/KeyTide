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
