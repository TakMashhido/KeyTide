"""E7: ns-3 system runs over contended Wi-Fi: starvation, authentication policy, jamming."""

import sys

import numpy as np
from common import SC, load, save

from keytide.ns3 import MODES, design_args, run_many
from keytide.system import Design

SEEDS = 4
DUR = 60


def base(nt, nr, mode, seed, **kw):
    d = Design(SC, nt, nr, 6 if nr == 1 else 4, 2048)
    return (
        dict(
            design_args(d),
            mode=MODES[mode],
            seed=seed,
            duration=DUR,
            cap=4096,
            pufBits=1380,
            pufUnlocks=10**6,
            demand=8000.0,
            stations=4,
        )
        | kw
    )


SETS = {
    "demand": [
        dict(nt=nt, nr=nr, mode=m, demand=float(q))
        for nt, nr in ((1, 1), (2, 1), (1, 2))
        for m in ("per_message", "gated")
        for q in (4000, 8000, 10000, 12000)
    ],
    "jam": [
        dict(nt=2, nr=1, mode=m, jamDuty=x, jamY0=3e-4)
        for m in ("per_message", "gated", "pqc")
        for x in (0.0, 0.02, 0.05, 0.1)
    ],
    "load": [dict(nt=2, nr=1, mode="gated", stations=4, stationRate=float(x)) for x in (0.1e6, 2e6, 4e6, 6e6)],
}

if __name__ == "__main__":
    name = sys.argv[1]
    puf = load("e6_puf")["designs"]["4"]["ell"]
    cfg = SETS[name]
    seeds = range(1, SEEDS + 1)
    jobs = [base(seed=s, **c) | dict(pufBits=puf) for c in cfg for s in seeds]
    res = run_many(jobs, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    rows = []
    for i, c in enumerate(cfg):
        g = res[i * SEEDS : (i + 1) * SEEDS]
        t = lambda k, g=g: np.array([x[k] for x in g], float)
        rows.append(
            c
            | dict(
                outage=1 - t("pass").sum() / t("blocks").sum(),
                blocks=t("blocks").sum(),
                denied=(t("denied") / t("rekeys")).tolist(),
                starve_min=(t("starve") / DUR * 60).tolist(),
                pads_fail=(t("pads_fail") / DUR).tolist(),
                pads=(t("pads") / DUR).tolist(),
                lat50=t("lat50").mean(),
                lat95=t("lat95").mean(),
                kB_block=t("classical_bytes").sum() / t("blocks").sum() / 1e3,
            )
        )
        x = rows[-1]
        print(
            c,
            "out %.3f denied %.4f starve/min %.2f padsfail/s %.0f lat95 %.0f ms kB/blk %.0f"
            % (
                x["outage"],
                np.mean(x["denied"]),
                np.mean(x["starve_min"]),
                np.mean(x["pads_fail"]),
                1e3 * x["lat95"],
                x["kB_block"],
            ),
        )
    save(f"e7_{name}", rows)
