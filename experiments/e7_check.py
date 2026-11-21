"""Compares ns-3 starvation counts with the exact pool chain at the same settings."""

import numpy as np
from common import SC, ledger, load, save

from keytide.reserve import unlock_rate
from keytide.system import Design

if __name__ == "__main__":
    rows, puf = [], load("e6_puf")["designs"]["4"]["ell"]
    for x in load("e7_demand"):
        d = Design(SC, x["nt"], x["nr"], 6 if x["nr"] == 1 else 4, 2048)
        tb, g = d.slots * SC.tau_c, x["mode"] == "gated"
        p = d.outage_shot()
        pred = 60 / tb * unlock_rate([p], [[1.0]], ledger(x["demand"], tb, g, 4096), d.ell, puf, unit=8)
        obs = np.array(x["starve_min"])
        rows.append(
            dict(
                cfg=f"{x['nt']}x{x['nr']}",
                mode=x["mode"],
                demand=x["demand"],
                ns3=float(obs.mean()),
                se=float(obs.std(ddof=1) / 2),
                chain=float(pred),
                outage=x["outage"],
                theory=p,
                blocks=x["blocks"],
            )
        )
        r = rows[-1]
        print(
            f"{r['cfg']} {r['mode']:12s} {r['demand']:7.0f} ns3 {r['ns3']:7.2f}+-{r['se']:.2f} chain {r['chain']:8.3g}"
            f"  out {r['outage']:.4f} / {p:.4f} ({r['blocks']:.0f} blocks)"
        )
    save("e7_check", rows)
