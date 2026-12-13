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


# Published methods: array, design families, authentication bits (fail, pass), own design rule
PER_MESSAGE, GATED = SCHEMES["per_message"], SCHEMES["gated"]
METHODS = {
    "wang18": ("siso11", ("max_rate",), PER_MESSAGE, "rate"),  # real-time selection; best cut is zero here
    "yuan20": ("hop12", ("max_rate",), PER_MESSAGE, "rate"),  # receiver diversity, summed apertures
    "kumar25": ("sel22", ("max_rate",), PER_MESSAGE, "rate"),  # CSI-based MIMO, strongest aperture
    "le26": ("siso11", ("min_pulses",), SCHEMES["le26"], "drift"),
    "lazzari26": ("siso11", ("min_pulses", "max_rate"), SCHEMES["response"], "reserve"),
    "giest25": ("siso11", ("min_pulses", "max_rate"), SCHEMES["pqc"], "reserve"),
}
OURS = {"ours11": "siso11", "ours12": "hop12", "ours22": "hop22"}
BOTH = ("min_pulses", "max_rate")


def evaluate(pts, puf, n_unlock):
    front = {}

    def run(arr, fams, vl, auth, rule, demand=DEMAND, key=None):
        cand = [x for x in pts if x["arr"] == arr and x["fam"] in fams]
        scored = pmap(score, [(x, vl, auth, demand, CAP, 64, puf) for x in cand])
        if key:  # every sustainable design, for the rate-unlock trade-off
            front[key] = [
                dict(rate=s["rate"], unlocks_year=s["unlocks_year"]) for s in scored if np.isfinite(s["unlocks_year"])
            ]
        s = choose(scored, rule)
        if s is None:
            return None, None, []
        find = lambda s: next(x for x in cand if (x["fam"], x["j"], x["ell"]) == (s["fam"], s["j"], s["ell"]))
        ok = sorted((s for s in scored if np.isfinite(s["unlocks_year"])), key=lambda s: s["unlocks_year"])
        return score((find(s), vl, auth, demand, CAP, 32, puf)), find(s), [find(s) for s in ok]

    def row(name, arr, fams, vl, auth, rule):
        r, x, best = run(arr, fams, vl, auth, rule, key=name)
        if r is None:
            print(name, rule, "infeasible")
            return dict(name=name, rule=rule, infeasible=True)
        r |= dict(name=name, rule=rule, life=n_unlock / r["unlocks_year"], per_pulse=r["key"] / x["pulses"])
        pools = [p for p in pmap(pool_needed, [(y, vl, auth, puf) for y in best]) if p]
        r["pool"] = min(pools) if pools else None  # best design of the method for the 5-a-year target
        print(
            f"{name:18s} {rule:8s} J={r['j']} ell={r['ell']:6d} {r['fam']:10s} net={r['rate'] / 1e3:5.1f}kb/s "
            f"unlocks/yr={r['unlocks_year']:.3g} pool5={r['pool']} life={r['life']:.3g}",
            flush=True,
        )
        return r

    rows = []
    for name, (arr, fams, auth, own) in METHODS.items():
        cands = [row(name, arr, fams, False, auth, own)]
        if own != "reserve":  # give the method our rule too and keep its better result
            cands.append(row(name, arr, fams, False, auth, "reserve"))
        ok = [c for c in cands if "infeasible" not in c]
        rows.append(min(ok, key=lambda c: c["unlocks_year"]) if ok else cands[0])
    for name, arr in OURS.items():
        rows.append(row(name, arr, BOTH, True, GATED, "reserve"))

    ablation = []
    for arr in ("siso11", "hop22"):
        for tag, vl, auth, rule in (
            ("full", True, GATED, "reserve"),
            ("fixed", False, GATED, "reserve"),
            ("ungated", True, PER_MESSAGE, "reserve"),
            ("rate_rule", True, GATED, "rate"),
            ("signatures", True, SCHEMES["pqc"], "reserve"),
        ):
            ablation.append(row(f"{arr}:{tag}", arr, BOTH, vl, auth, rule) | dict(arr=arr, tag=tag))

    sweep = []
    for scheme, auth, vl in [(s, a, False) for s, a in SCHEMES.items()] + [("keytide", GATED, True)]:
        for demand in (2000, 4000, 8000, 12000, 16000):
            r, _, _ = run("siso11", BOTH, vl, auth, "reserve", demand=demand)
            sweep.append(dict(scheme=scheme, demand=demand, unlocks_year=r and r["unlocks_year"]))
            print(scheme, demand, r and f"{r['unlocks_year']:.3g}", flush=True)
    return dict(rows=rows, ablation=ablation, sweep=sweep, front=front)


if __name__ == "__main__":
    if sys.argv[1] == "designs":
        jobs = [
            (arr, fam, j, ell)
            for arr in ARRAYS
            for fam in BOTH
            for j in J_RANGE
            for ell in (ELLS if fam == "min_pulses" else ELLS[::2])
        ]
        pts = pmap(design, jobs)
        save("e14_designs", pts)
        print(len(pts), "designs")
    else:
        e8 = load("e8_benchmark")
        out = evaluate(load("e14_designs"), e8["puf"], e8["n_unlock"])
        save("e14_methods", out | dict(ladder=list(map(int, LADDER)), demand=DEMAND, cap=CAP))
