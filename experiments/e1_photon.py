"""E1: photon-number-resolved check of the finite-key bound and of the scalar-gain reduction."""

import numpy as np
from common import SC, pmap, save

from keytide.photon import bound_length, ideal_length, labelled_blocks
from keytide.system import Design


def work(a):
    scheme, nt, nr, j, seed = a
    d = Design(SC, nt, nr, j, 2048, scheme)
    rng = np.random.default_rng([1, seed, nt, nr, j])
    viol = out = n = 0
    ratio = []
    for _ in range(5):
        obs, s0, s1, c1 = labelled_blocks(d, rng, 10000)
        lb, ideal = bound_length(d, obs), ideal_length(d, obs, s0, s1, c1)
        ok = lb > 0
        viol += int((lb[ok] > ideal[ok]).sum())
        ratio.append((lb[ok] / ideal[ok]).mean())
        out += int((lb < d.ell).sum())
        n += len(lb)
    return dict(
        scheme=scheme,
        nt=nt,
        nr=nr,
        j=j,
        blocks=n,
        violations=viol,
        tight=float(np.mean(ratio)),
        outage=out / n,
        theory=d.outage_shot(),
    )


if __name__ == "__main__":
    cfg = [
        ("hop", nt, nr, j, s)
        for nt, nr, j in ((1, 1, 6), (2, 1, 6), (4, 1, 6), (1, 2, 4), (2, 2, 4), (1, 1, 8))
        for s in range(4)
    ]
    r = pmap(work, cfg)
    save("e1_photon", r)
    for i in range(0, len(r), 4):
        g = r[i : i + 4]
        print(
            g[0]["nt"],
            g[0]["nr"],
            g[0]["j"],
            "viol",
            sum(x["violations"] for x in g),
            "of",
            sum(x["blocks"] for x in g),
            "tight %.2f" % np.mean([x["tight"] for x in g]),
            "out %.4f th %.4f" % (np.mean([x["outage"] for x in g]), g[0]["theory"]),
        )
