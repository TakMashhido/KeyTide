"""E8: complete designs on the same link, latency limit, demand, pool and measured PUF."""

import numpy as np
from common import SC, ledger, load, pmap, save

from keytide.finitekey import cached_source
from keytide.reserve import bit_time, unlock_rate
from keytide.system import Design

DEMAND, CAP, J_MAX = 8000, 16384, 8  # bit/s, bits, coherence slots (162 ms)
CLEAR, BLOCK = 600.0, 0.2  # mean clear and blocked times, s
ELLS = [int(1024 * 2 ** (k / 2)) for k in range(0, 11)]
YEAR = 365.25 * 86400


def outage(a):
    scheme, nt, nr, j, ell, kind = a
    d = Design(SC, nt, nr, j, ell, scheme)
    if kind == "max_rate":
        d = d.with_(src=cached_source("max_rate", SC.sec, d.link, d.pulses))
    p = d.outage_shot() if np.isfinite(d.g_th) else 1.0
    return dict(scheme=scheme, nt=nt, nr=nr, j=j, ell=ell, kind=kind, p=min(max(p, 0.0), 1.0))


def books(r, gated):
    tb = r["j"] * SC.tau_c
    led = ledger(DEMAND, tb, gated, CAP)
    return tb, led, *led.steps(r["ell"])


def drift(r, gated):
    _, _, fail, gain = books(r, gated)
    return (1 - r["p"]) * gain - r["p"] * fail


def score(a):
    r, gated, puf = a
    tb, led, fail, gain = books(r, gated)
    p = r["p"]
    out = dict(r, gated=gated, tb=tb, rate=((1 - p) * (r["ell"] - led.pads_pass) - p * led.pads_fail) / tb)
    out["turb"] = bit_time(p, 1.0, led.usable, fail, gain, unit=16) * tb if gain > 0 and led.usable > fail else tb
    cb, bc = -np.expm1(-tb / CLEAR), -np.expm1(-tb / BLOCK)
    u = unlock_rate([p, 1.0], [[1 - cb, cb], [bc, 1 - bc]], led, r["ell"], puf, unit=16 if tb < 0.09 else 32)
    return out | dict(unlocks_year=YEAR / tb * u)


def pick(scored, slack=1.25):
    """Reserve-optimal rule: highest net rate among designs within `slack` of the fewest unlocks."""
    best = min(x["unlocks_year"] for x in scored)
    return max((x for x in scored if x["unlocks_year"] <= slack * best), key=lambda x: x["rate"])


if __name__ == "__main__":
    e6 = load("e6_puf")
    puf, n_unlock = e6["designs"]["4"]["ell"], int(np.median(e6["unlocks"]))
    grid = [
        (s, nt, nr, j, ell, kind)
        for s, nt, nr, kind in (
            ("siso", 1, 1, "max_rate"),
            ("siso", 1, 1, "min_pulses"),
            ("big", 1, 2, "min_pulses"),
            ("hop", 1, 2, "min_pulses"),
            ("hop", 2, 1, "min_pulses"),
            ("hop", 2, 2, "max_rate"),
            ("hop", 2, 2, "min_pulses"),
            ("big", 1, 4, "min_pulses"),
        )
        for j in range(3, J_MAX + 1)
        for ell in ELLS
    ]
    pts = pmap(outage, grid)
    sel = lambda s, nt, nr, kind: [
        r for r in pts if (r["scheme"], r["nt"], r["nr"], r["kind"]) == (s, nt, nr, kind) and r["p"] < 1
    ]
    by_rate = lambda rs, g: max(rs, key=lambda r: (1 - r["p"]) * r["ell"] / r["j"])

    def by_drift(rs, g):  # smallest block whose expected ledger balance is non-negative
        ok = [r for r in rs if drift(r, g) >= 0]
        return min(ok, key=lambda r: (r["j"], -drift(r, g))) if ok else None

    def by_reserve(rs, g):
        s = pmap(score, [(r, g, puf) for r in rs if drift(r, g) > 0 and r["p"] < 0.3])
        return pick(s)

    rows = []
    for name, key, rule, gated in (
        ("SISO, throughput-optimal", ("siso", 1, 1, "max_rate"), by_rate, False),
        ("SISO, drift rule", ("siso", 1, 1, "min_pulses"), by_drift, False),
        ("2x2, throughput-optimal", ("hop", 2, 2, "max_rate"), by_rate, False),
        ("2x2, drift rule", ("hop", 2, 2, "min_pulses"), by_drift, False),
        ("2x2, reserve-optimal, per-message", ("hop", 2, 2, "min_pulses"), by_reserve, False),
        ("KeyTide 1x1", ("siso", 1, 1, "min_pulses"), by_reserve, True),
        ("KeyTide 2x1", ("hop", 2, 1, "min_pulses"), by_reserve, True),
        ("KeyTide 1x2", ("hop", 1, 2, "min_pulses"), by_reserve, True),
        ("Equal-area single 1x2", ("big", 1, 2, "min_pulses"), by_reserve, True),
        ("KeyTide 2x2", ("hop", 2, 2, "min_pulses"), by_reserve, True),
    ):
        r = rule(sel(*key), gated)
        if r is None:
            rows.append(dict(name=name, infeasible=True))
            continue
        x = r if "turb" in r else score((r, gated, puf))
        x |= dict(name=name, life_years=n_unlock / x["unlocks_year"] if x["unlocks_year"] else np.inf)
        rows.append(x)
        print(
            f"{name:36s} J={x['j']} ell={x['ell']:6d} p={x['p']:.2e} net={x['rate'] / 1e3:6.1f}kb/s "
            f"turb-only MTTS={x['turb']:.2e}s unlocks/yr={x['unlocks_year']:.3g} PUF life={x['life_years']:.3g}yr"
        )
    save("e8_benchmark", dict(rows=rows, demand=DEMAND, cap=CAP, puf=puf, n_unlock=n_unlock, grid=pts))
