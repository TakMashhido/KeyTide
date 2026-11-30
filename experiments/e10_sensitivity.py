"""E10: do the conclusions survive away from the reference link? Turbulence and distance sweeps."""

import sys
from dataclasses import replace

import numpy as np
from common import SC, load, pmap, save
from e8_benchmark import drift, pick, score

from keytide.finitekey import cached_source
from keytide.system import Design

ELLS = [1024, 1448, 2048, 2896, 4096, 8192]
RULES = {"throughput 1x1": ("siso", 1, 1, "max_rate"), "keytide 1x1": ("siso", 1, 1, "min_pulses"),
         "keytide 2x1": ("hop", 2, 1, "min_pulses"), "keytide 1x2": ("hop", 1, 2, "min_pulses"), "keytide 2x2": ("hop", 2, 2, "min_pulses")}  # fmt: skip  # noqa: E501


def scenario(axis, v):
    if axis == "cn2":
        return replace(SC, cn2=v)
    return replace(SC, distance=v * 1e3, beam_radius=SC.beam_radius * v / 3)


def work(a):
    axis, v, rule, puf = a
    sc = scenario(axis, v)
    scheme, nt, nr, kind = RULES[rule]
    slots = range(1, max(2, int(0.1625 / sc.tau_c)) + 1)  # same 162 ms latency limit
    pts = []
    for ell in ELLS:
        for j in slots:
            d = Design(sc, nt, nr, j, ell, scheme)
            if kind == "max_rate":
                d = d.with_(src=cached_source("max_rate", sc.sec, d.link, d.pulses))
            p = d.outage_shot() if np.isfinite(d.g_th) else 1.0
            pts.append(dict(scheme=scheme, nt=nt, nr=nr, j=j * sc.tau_c / SC.tau_c, ell=ell, p=min(max(p, 0.0), 1.0)))
    out = dict(axis=axis, x=v, rule=rule, sigma2=float(sc.fading().scintillation), tau_c=sc.tau_c)
    if kind == "max_rate":
        best = max(pts, key=lambda r: (1 - r["p"]) * r["ell"] / r["j"])
        return out | score((best, False, puf))
    ok = [r for r in pts if r["p"] < 0.3 and drift(r, True) > 0]
    if not ok:
        return out | dict(unlocks_year=None)
    s = [score((r, True, puf)) for r in ok]
    return out | pick(s)


if __name__ == "__main__":
    puf = load("e6_puf")["designs"]["4"]["ell"]
    sweeps = {"cn2": [1e-15, 3e-15, 1e-14, 3e-14, 1e-13], "km": [1, 2, 3, 4, 5]}
    axis = sys.argv[1]
    if len(sys.argv) > 2:  # a subset of the sweep, for running in parts
        sweeps[axis] = [float(v) for v in sys.argv[2].split(",")]
    r = pmap(work, [(axis, v, k, puf) for v in sweeps[axis] for k in RULES])
    save(f"e10_{axis}" + (f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""), r)
    for x in r:
        u = x["unlocks_year"]
        head = f"{axis} {x['x']} {x['rule']:15s} s2 {x['sigma2']:.2f}"
        if u is None:
            print(head, "infeasible")
        else:
            print(
                head, f"unlocks/yr {u:.3g} p {x['p']:.2g} Tb {x['tb'] * 1e3:.0f}ms ell {x['ell']} rate {x['rate'] / 1e3:.1f}"
            )
