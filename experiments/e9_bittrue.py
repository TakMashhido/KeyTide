"""E9: bit-true post-processing of complete blocks (Cascade, verification, Toeplitz, MAC)."""

import numpy as np
from common import SC, pmap, save

from keytide.finitekey import key_length
from keytide.postproc import cascade, efficiency, poly_mac, toeplitz
from keytide.system import Design


def work(a):
    nt, nr, j, seed = a
    d = Design(SC, nt, nr, j, 2048)
    rng = np.random.default_rng([9, *a])
    nx, mx, nz, mz = d.counts(rng, 1)
    passed = bool(key_length(d.source, SC.sec, nx, mx, nz, mz)[0] >= d.ell)
    n, m = int(nx.sum()), int(mx.sum())
    out = dict(nt=nt, nr=nr, j=j, passed=passed, n=n)
    if not passed:
        return out
    alice = rng.integers(0, 2, n, np.uint8)
    bob = alice.copy()
    bob[rng.choice(n, m, replace=False)] ^= 1
    fixed, leak = cascade(alice, bob, m / n, rng)
    seed_v, seed_pa = rng.integers(0, 2, n + 39, np.uint8), rng.integers(0, 2, n + d.ell - 1, np.uint8)
    verified = bool((toeplitz(alice, 40, seed_v) == toeplitz(fixed, 40, seed_v)).all())
    ka, kb = toeplitz(alice, d.ell, seed_pa), toeplitz(fixed, d.ell, seed_pa)
    key, pad = (int.from_bytes(rng.bytes(16), "big") for _ in range(2))
    tr = np.packbits(np.r_[seed_v, seed_pa[:2000]]).tobytes()
    tag = poly_mac(tr, key, pad)
    forged = bytes([tr[0] ^ 1]) + tr[1:]
    return out | dict(
        f=efficiency(leak, n, m / n),
        verified=verified,
        equal=bool((ka == kb).all()),
        within_budget=leak <= 1.2 * n * -(m / n * np.log2(m / n) + (1 - m / n) * np.log2(1 - m / n)),
        tag_ok=tag == poly_mac(tr, key, pad),
        forgery_rejected=poly_mac(forged, key, pad) != tag,
        ones=float(ka.mean()),
    )


if __name__ == "__main__":
    r = pmap(work, [(nt, nr, j, s) for nt, nr, j in ((1, 1, 8), (2, 1, 8), (2, 2, 5)) for s in range(100)])
    save("e9_bittrue", r)
    p = [x for x in r if x["passed"]]
    print(
        "blocks",
        len(r),
        "passed",
        len(p),
        "keys equal",
        sum(x["equal"] for x in p),
        "verified",
        sum(x["verified"] for x in p),
        "tags",
        sum(x["tag_ok"] for x in p),
        "forgeries rejected",
        sum(x["forgery_rejected"] for x in p),
        "f mean %.3f p95 %.3f" % (np.mean([x["f"] for x in p]), np.quantile([x["f"] for x in p], 0.95)),
        "within budget %.3f" % np.mean([x["within_budget"] for x in p]),
        "n",
        min(x["n"] for x in p),
        max(x["n"] for x in p),
    )
