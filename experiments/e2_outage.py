"""E2: finite-key outage versus block duration and aperture scheme."""

import numpy as np
from common import SC, pmap, save

from keytide.system import Design

CFG = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2)]
N = 1_500_000


def curve(a):
    nt, nr, j = a
    d = Design(SC, nt, nr, j, 2048)
    if not np.isfinite(d.g_th):
        return None
    th = d.outage_shot()
    row = dict(
        nt=nt,
        nr=nr,
        j=j,
        g=d.g_th,
        shot=d.shot,
        scalar=d.outage(),
        theory=th,
        chernoff=float(np.exp(d.gg.log_chernoff(d.g_th, d.branches))),
        loggg=float(d.gg.log_outage_bound(d.g_th, d.branches)),
    )
    if th > 1e-5:
        k = int(min(N, max(4e4, 400 / th)))
        o = d.simulate(np.random.default_rng([2, nt, nr, j]), k)
        row |= dict(mc=float(o.mean()), n=k)
    return row


def scheme(a):
    s, nt, nr, j = a
    d = Design(SC, nt, nr, j, 2048, s)
    rng = np.random.default_rng([22, nt, nr, j, len(s)])
    if s == "prts":
        cuts = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
        o = [float(d.with_(cut=c, src=d.source).simulate(rng, 300_000).mean()) for c in cuts]
        return dict(scheme=s, nt=nt, nr=nr, j=j, mc=min(o), cut=cuts[int(np.argmin(o))], n=300_000)
    n = N if s in ("select", "hop", "big") else 400_000
    return dict(
        scheme=s,
        nt=nt,
        nr=nr,
        j=j,
        mc=float(d.simulate(rng, n).mean()),
        n=n,
        theory=d.outage_shot() if s in ("hop", "siso", "big") else None,
    )


if __name__ == "__main__":
    a = [x for x in pmap(curve, [(t, r, j) for t, r in CFG for j in range(3, 13)]) if x]
    b = pmap(
        scheme,
        [
            ("siso", 1, 1, 6),
            ("prts", 1, 1, 6),
            ("split", 2, 1, 6),
            ("split", 4, 1, 6),
            ("hop", 2, 1, 6),
            ("hop", 4, 1, 6),
            ("select", 2, 1, 6),
            ("select", 4, 1, 6),
            ("big", 1, 2, 4),
            ("hop", 1, 2, 4),
            ("hop", 2, 2, 4),
            ("big", 1, 4, 3),
            ("hop", 1, 4, 3),
            ("hop", 4, 4, 3),
            ("siso", 1, 1, 4),
            ("hop", 2, 1, 4),
            ("split", 2, 1, 4),
        ],
    )
    save("e2_outage", dict(curves=a, schemes=b))
    print(
        "max |log10 mc/theory| for mc events>100:",
        max(abs(np.log10(x["mc"] / x["theory"])) for x in a if x.get("mc", 0) * x.get("n", 0) > 100),
    )
    for x in b:
        print(x)
