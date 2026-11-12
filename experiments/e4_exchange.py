"""E4: the exchange law. Starvation time versus apertures, hold-up time and margin; blockage ceiling."""

import numpy as np
from common import SC, ledger, pmap, save

from keytide.reserve import bit_time, lundberg, modulated_exponent, simulate_pool
from keytide.system import Design

DEMAND = 8000


def point(a):
    nt, nr, j = a
    d = Design(SC, nt, nr, j, 2048)
    tb = j * SC.tau_c
    p = d.outage_shot()
    out, trace = [], None
    for cap in (4096, 6144, 8192, 12288, 16384, 24576):
        led = ledger(DEMAND, tb, True, cap)
        fail, gain = led.steps(d.ell)
        kappa = 1 + gain / fail
        if (1 - p) * kappa <= 1 or led.usable < 2 * fail:
            continue
        t = bit_time(p, 1.0, led.usable, fail, gain)
        rate = d.gg.rate(d.g_th)
        c8, f8, g8 = led.usable // 8, -(-fail // 8), gain // 8  # the lattice on which T is computed
        out.append(
            dict(
                nt=nt,
                nr=nr,
                j=j,
                cap=cap,
                p=p,
                g=d.g_th,
                lnT=float(np.log(t)),
                holdup=led.usable / DEMAND,
                E=d.branches * led.usable / fail * rate,
                Eref=c8 / f8 * lundberg(p, 1 + g8 / f8),
            )
        )
        if t < 2e4:  # the same ledger driven by simulated finite-key outages
            if trace is None:
                trace = d.simulate(np.random.default_rng([4, nt, nr, j]), int(min(1e6, max(1.5e5, 3000 / p))))
            hits = simulate_pool(trace, led.usable, gain, fail, led.usable)
            if hits > 20:
                out[-1] |= dict(lnT_mc=float(np.log(len(trace) / hits)), hits=hits)
    return out


def ceiling(a):
    nt, tau_b = a
    d = Design(SC, nt, 1, 6, 2048)
    tb = 6 * SC.tau_c
    fail, gain = ledger(DEMAND, tb, True, 1).steps(d.ell)
    qbb = np.exp(-tb / tau_b)
    q = np.array([[np.exp(-tb / 600), -np.expm1(-tb / 600)], [1 - qbb, qbb]])
    p = d.outage_shot()
    return dict(
        nt=nt,
        tau_b=tau_b,
        p=p,
        theta=modulated_exponent([p, 1.0], q, 1 + gain / fail),
        theta_iid=lundberg(p, 1 + gain / fail),
        cap=-np.log(qbb),
    )


if __name__ == "__main__":
    pts = sum(pmap(point, [(nt, nr, j) for nt, nr in ((1, 1), (2, 1), (4, 1), (1, 2), (2, 2)) for j in (4, 5, 6, 7, 8)]), [])
    cei = pmap(ceiling, [(nt, tb) for nt in (1, 2, 3, 4, 6, 8, 12, 16) for tb in (0.02, 0.1, 0.4)])
    save("e4_exchange", dict(points=pts, ceiling=cei))
    print(len(pts), "points; E[T] >= exp(theta C/d)/2 holds:", all(x["lnT"] >= x["Eref"] - np.log(2) for x in pts))
    e = np.array([[x["E"], x["Eref"], x["lnT"]] for x in pts])
    print("min lnT-Eref", (e[:, 2] - e[:, 1]).min(), "max", (e[:, 2] - e[:, 1]).max(), "corr", np.corrcoef(e.T)[2])
    mc = [(x["lnT"], x["lnT_mc"]) for x in pts if "lnT_mc" in x]
    print("mc", len(mc), np.round(mc, 2).tolist())
