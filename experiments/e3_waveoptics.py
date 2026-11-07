"""E3: wave-optics validation of Gamma-Gamma branches, their independence and coherence time."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from keytide.system import Scenario
from keytide.waveoptics import SplitStep

SC = Scenario()
RX = [(0, 0), (0.025, 0), (0.05, 0), (0.10, 0)]
OUT = Path(__file__).parents[1] / "results/e3_waveoptics.npz"


def work(a):
    seed, n = a
    rng = np.random.default_rng([3, seed])
    ss = SplitStep(SC)
    shift = {f"t{q}": int(round(q * SC.wind * SC.tau_c / ss.dx)) for q in (0.25, 0.5, 1.0)}
    rows = []
    for _ in range(n):
        s = ss.screens(rng)
        row = ss.power(s, 0.0, RX)
        row += [ss.power(s, d, RX[:1])[0] for d in (0.025, 0.05, 0.10)]
        row += [ss.power([np.roll(p, k, 0) for p in s], 0.0, RX[:1])[0] for k in shift.values()]
        rows.append(row)
    return rows


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    t = time.time()
    with ProcessPoolExecutor(8) as ex:
        rows = np.array(sum(ex.map(work, [(i, total // 8) for i in range(8)]), []))
    np.savez(OUT, p=rows)
    x = rows / rows.mean(0)
    gg = SC.fading()
    lab = ["rx0", "rx2.5", "rx5", "rx10", "tx2.5", "tx5", "tx10", "t.25", "t.5", "t1"]
    print(
        json.dumps(
            dict(
                n=len(x),
                secs=round(time.time() - t),
                scint=round(x[:, 0].var(), 3),
                model=round(gg.scintillation, 3),
                ab=[gg.alpha, gg.beta],
                corr={k: round(float(np.corrcoef(x[:, 0], x[:, i])[0, 1]), 3) for i, k in enumerate(lab)},
            )
        )
    )
