"""E5: smallest volatile pool that keeps PUF use within budget, versus demand and apertures."""

import numpy as np
from common import SC, ledger, load, pmap, save

from keytide.reserve import unlock_rate

YEAR = 365.25 * 86400
TARGET = 5.0  # unlocks per year
CAP_MAX = 65536
CFG = {"1x1": ("siso", 1, 1), "2x1": ("hop", 2, 1), "1x2": ("hop", 1, 2), "2x2": ("hop", 2, 2)}
UNIT = 64
DEMANDS = (2000, 4000, 8000, 12000, 16000, 24000, 32000)


def per_year(r, demand, cap, gated, puf, blocked):
    """PUF unlocks per year of design r with a pool of cap bits (inf if not sustainable)."""
    tb = r["j"] * SC.tau_c
    led = ledger(demand, tb, gated, cap)
    fail, gain = led.steps(r["ell"])
    if gain < UNIT or (1 - r["p"]) * gain <= r["p"] * fail or led.usable <= fail:
        return np.inf
    cb, bc = -np.expm1(-tb / 600.0), -np.expm1(-tb / blocked)
    return YEAR / tb * unlock_rate([r["p"], 1.0], [[1 - cb, cb], [bc, 1 - bc]], led, r["ell"], puf, unit=UNIT)


def work(a):
    name, demand, gated, puf, blocked, pts = a
    best, arg = CAP_MAX + 256, None

    def meets(r, cap):
        return per_year(r, demand, cap, gated, puf, blocked) <= TARGET

    for r in pts:
        if not meets(r, best - 256):  # cannot improve on the incumbent
            continue
        lo, hi = 0, best - 256
        while hi - lo > 256:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if meets(r, mid) else (mid, hi)
        best, arg = hi, r
    return dict(
        cfg=name,
        demand=demand,
        gated=gated,
        blocked=blocked,
        cap=best if arg else None,
        j=arg and arg["j"],
        ell=arg and arg["ell"],
        p=arg and arg["p"],
    )


def shortest(a):
    """Shortest block (coherence slots) that meets the PUF budget with a pool of cap bits."""
    name, demand, cap, puf, pts = a
    for r in sorted(pts, key=lambda r: r["j"]):
        if per_year(r, demand, cap, True, puf, 0.2) <= TARGET:
            return dict(cfg=name, demand=demand, cap=cap, j=r["j"], ell=r["ell"], p=r["p"], ms=1e3 * r["j"] * SC.tau_c)
    return dict(cfg=name, demand=demand, cap=cap, j=None, ell=None, p=None, ms=None)


if __name__ == "__main__":
    e8 = load("e8_benchmark")
    jobs, quick = [], []
    for name, (s, nt, nr) in CFG.items():
        pts = [
            r for r in e8["grid"] if (r["scheme"], r["nt"], r["nr"], r["kind"]) == (s, nt, nr, "min_pulses") and r["p"] < 0.3
        ]
        pts.sort(key=lambda r: abs(np.log10(max(r["p"], 1e-12)) + 3))  # promising designs first
        quick += [(name, q, int(2.6 * q), e8["puf"], pts) for q in DEMANDS]
        for q in DEMANDS:
            jobs.append((name, q, True, e8["puf"], 0.2, pts))
            if name in ("1x1", "2x2"):
                jobs.append((name, q, False, e8["puf"], 0.2, pts))
    rows = pmap(work, jobs)
    lat = pmap(shortest, quick)
    save("e5_provision", dict(pool=rows, latency=lat))
    for name in CFG:
        print(
            "latency", name, [(x["demand"] // 1000, x["ms"] and round(x["ms"]), x["ell"]) for x in lat if x["cfg"] == name]
        )
    for g in (True, False):
        for name in CFG:
            v = [
                (x["demand"] // 1000, x["cap"] and round(x["cap"] / 1024, 1), x["j"], x["ell"])
                for x in rows
                if x["cfg"] == name and x["gated"] == g
            ]
            if v:
                print(name, "gated" if g else "per-msg", v)
