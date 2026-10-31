"""Shared settings for all experiments."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

from keytide.system import GATED, PER_MESSAGE, Ledger, Scenario  # noqa: E402

ROOT = Path(__file__).parents[1]
RES = ROOT / "results"
SC = Scenario()
WORKERS = int(os.environ.get("KEYTIDE_WORKERS", 6))


def ledger(demand, tb, gated, cap):
    """Per-block ledger for a demand in bit/s and a block of tb seconds."""
    return Ledger(int(np.ceil(demand * tb)), *(GATED if gated else PER_MESSAGE), int(cap))


def pmap(f, items, workers=WORKERS):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(f, items))


def save(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def load(name):
    return json.loads((RES / f"{name}.json").read_text())
