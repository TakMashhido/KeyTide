"""E11: published authentication schemes on the same link, pool, blockage and PUF.

Every scheme gets its own best block design (reserve-optimal rule), so that only the key
spent on authentication differs. Costs are (bits per failed block, bits per passed block).
"""

import sys

import numpy as np
from common import SC, load, pmap, save
from e8_benchmark import BLOCK, CLEAR, YEAR, pick

from keytide.reserve import unlock_rate
from keytide.system import Ledger

CAP, TARGET = 16384, 5.0
DEMANDS = (1000, 2000, 4000, 8000, 12000, 16000)
SCHEMES = {
    "le26": (1440, 1440),  # Le et al. 2026, Eq. (11): full burn at every attempt
    "per_message": (384, 768),  # one recycled-hash pad per message, stop after message 3
    "two_keys": (512, 512),  # two one-time keys (128-bit selector + 128-bit pad) per round
    "response": (256, 256),  # De Lazzari et al. 2026: one one-time key per round
    "gated": (0, 256),  # this work
    "pqc": (0, 0),  # signatures only, computational security
}
ARRAYS = {"1x1": ("siso", 1, 1), "2x2": ("hop", 2, 2)}


def evaluate(a, unit=None):
    r, scheme, demand, cap, puf = a
    tb = r["j"] * SC.tau_c
    unit = unit or (16 if tb < 0.09 else 32)  # as in E8
    led = Ledger(int(np.ceil(demand * tb)), *SCHEMES[scheme], cap)
    fail, gain = led.steps(r["ell"])
    p = r["p"]
    if gain < unit or (1 - p) * gain <= p * fail or led.usable <= fail:
        return None
    cb, bc = -np.expm1(-tb / CLEAR), -np.expm1(-tb / BLOCK)
    u = unlock_rate([p, 1.0], [[1 - cb, cb], [bc, 1 - bc]], led, r["ell"], puf, unit=unit)
    rate = ((1 - p) * (r["ell"] - led.pads_pass) - p * led.pads_fail) / tb
    return dict(
        scheme=scheme, demand=demand, cap=cap, j=r["j"], ell=r["ell"], p=p, tb=tb, rate=rate, unlocks_year=YEAR / tb * u
    )


def smallest_pool(a):
    """Smallest pool (256-bit steps) for which some design needs at most TARGET unlocks a year."""
    name, scheme, demand, pts, puf = a
    ok = lambda cap: any((x := evaluate((r, scheme, demand, cap, puf), 64)) and x["unlocks_year"] <= TARGET for r in pts)
    lo, hi = 0, 65536
    if not ok(hi):
        return dict(cfg=name, scheme=scheme, demand=demand, pool=None)
    while hi - lo > 256:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return dict(cfg=name, scheme=scheme, demand=demand, pool=hi)


if __name__ == "__main__":
    e8 = load("e8_benchmark")
    pts = {
        n: [r for r in e8["grid"] if (r["scheme"], r["nt"], r["nr"], r["kind"]) == (*k, "min_pulses") and r["p"] < 0.3]
        for n, k in ARRAYS.items()
    }
    if sys.argv[1] == "sweep":
        rows = []
        for n in ARRAYS:
            jobs = [(r, s, q, CAP, e8["puf"]) for s in SCHEMES for q in DEMANDS for r in pts[n]]
            res = [x for x in pmap(evaluate, jobs) if x]
            for s in SCHEMES:
                for q in DEMANDS:
                    c = [x for x in res if x["scheme"] == s and x["demand"] == q]
                    if c:
                        rows.append(x := pick(c) | dict(cfg=n, life=e8["n_unlock"]))
                        x["life"] /= x["unlocks_year"]
                        print(
                            f"{n} {s:12s} {q:6d} {x['tb'] * 1e3:4.0f}ms ell={x['ell']:6d} p={x['p']:.1e}"
                            f" net={x['rate'] / 1e3:5.1f} unlocks/yr={x['unlocks_year']:.3g} life={x['life']:.3g}"
                        )
        save("e11_sweep", rows)
    else:
        rows = pmap(smallest_pool, [(n, s, 8000, pts[n], e8["puf"]) for n in ARRAYS for s in SCHEMES])
        for x in rows:
            print(x)
        save("e11_pool", rows)
