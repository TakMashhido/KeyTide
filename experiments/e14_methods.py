"""E14: published methods and KeyTide on one link, with variable-length output and an ablation.

Stage `designs` computes, for every block design, the fixed-length outage and the
variable-length ladder P(output >= ell_k). Stage `eval` scores the methods. Each published
method keeps its own array, transmission scheme, authentication cost and fixed output
length. For its block design it gets the better of its own rule and our reserve-optimal rule.
"""

import sys

import numpy as np
from common import SC, load, pmap, save
from e8_benchmark import BLOCK, CLEAR, YEAR
from e11_schemes import SCHEMES

from keytide.finitekey import cached_source
from keytide.reserve import unlock_rate_mix
from keytide.system import LADDER, Design

CAP, TARGET, DEMAND = 16384, 5.0, 8000
J_RANGE = range(3, 9)
ELLS = [int(1024 * 2 ** (k / 2)) for k in range(0, 11)]
ARRAYS = {"siso11": (1, 1, "siso"), "hop12": (1, 2, "hop"), "hop22": (2, 2, "hop"), "sel22": (2, 2, "select")}
MC_BLOCKS = 200_000
L = np.array(LADDER)


def design(a):
    """Fixed-length outage and variable-length ladder of one design."""
    arr, fam, j, ell = a
    nt, nr, scheme = ARRAYS[arr]
    d = Design(SC, nt, nr, j, ell, scheme)
    if fam == "max_rate":
        d = d.with_(src=cached_source("max_rate", SC.sec, d.link, d.pulses))
    if scheme == "select":  # no closed form: count-level Monte Carlo
        rng = np.random.default_rng([j, ell, len(fam)])
        p = float(d.simulate(rng, MC_BLOCKS).mean())
        ge = d.ladder_mc(rng, MC_BLOCKS)
    else:
        p = float(min(max(d.outage_shot(), 0.0), 1.0)) if np.isfinite(d.g_th) else 1.0
        ge = d.ladder()
    return dict(arr=arr, fam=fam, j=j, ell=ell, p=p, ge=list(map(float, ge)), pulses=d.pulses)


def outcomes(x, vl, auth, demand):
    """Block outcomes (probability in clear and blocked state, credit, draw) and net rate."""
    tb = x["j"] * SC.tau_c
    dem = int(np.ceil(demand * tb))
    a_f, a_p = auth
    if vl:
        ge = np.r_[x["ge"], 0.0]
        pk = ge[:-1] - ge[1:]
        credits, pf = L, 1 - ge[0]
    else:
        pk, credits, pf = np.array([1 - x["p"]]), np.array([x["ell"]]), x["p"]
    out = [((pf, 1.0), 0, dem + a_f)] + [((q, 0.0), c, dem + a_p) for q, c in zip(pk, credits, strict=True) if q > 0]
    rate = (float(pk @ (credits - a_p)) - pf * a_f) / tb
    drift = float(pk @ (credits - a_p - dem)) - pf * (dem + a_f)
    return tb, dem, out, rate, drift, float(pk @ credits)


def score(a):
    x, vl, auth, demand, cap, unit, puf = a
    tb, dem, out, rate, drift, key = outcomes(x, vl, auth, demand)
    base = {k: v for k, v in x.items() if k != "ge"} | dict(
        vl=vl, auth=auth, demand=demand, cap=cap, tb=tb, rate=rate, drift=drift, key=key, working=dem + auth[1]
    )
    if drift <= 0 or cap - (dem + auth[1]) <= dem + auth[0]:
        return base | dict(unlocks_year=np.inf)
    cb, bc = -np.expm1(-tb / CLEAR), -np.expm1(-tb / BLOCK)
    u = unlock_rate_mix(out, [[1 - cb, cb], [bc, 1 - bc]], cap, puf, unit)
    return base | dict(unlocks_year=YEAR / tb * u)


def choose(scored, rule):
    ok = [s for s in scored if np.isfinite(s["unlocks_year"])]
    if not ok:
        return None
    if rule == "rate":
        return max(ok, key=lambda s: s["rate"])
    if rule == "drift":  # Le et al.: shortest block with non-negative mean drift
        return min(ok, key=lambda s: (s["j"], -s["drift"]))
    best = min(s["unlocks_year"] for s in ok)  # reserve-optimal
    return max((s for s in ok if s["unlocks_year"] <= 1.25 * best), key=lambda s: s["rate"])


def pool_needed(a):
    """Smallest pool (128-bit steps) for which the design needs at most TARGET unlocks a year."""
    x, vl, auth, puf = a
    if x is None:
        return None
    ok = lambda cap: score((x, vl, auth, DEMAND, cap, 128, puf))["unlocks_year"] <= TARGET
    lo, hi = 0, 65536
    if not ok(hi):
        return None
    while hi - lo > 128:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi
