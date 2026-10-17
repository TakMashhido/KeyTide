"""Bit-true classical post-processing: Cascade, Toeplitz hashing, GF(2^128) MAC, BCH sketch."""

from __future__ import annotations

import galois
import numpy as np
from scipy.signal import fftconvolve

from .finitekey import h2


def cascade(a: np.ndarray, b: np.ndarray, qber: float, rng, passes: int = 14):
    """Cascade reconciliation with full backtracking. Returns (corrected b, leaked parity bits)."""
    n = len(a)
    b = b.copy()
    err = (a ^ b).astype(np.int8)  # tracked only through parities below
    k0 = max(int(2 ** np.ceil(np.log2(1 / max(qber, 1e-4)))), 4)
    sizes = [k0, 4 * k0] + [n // 2] * (passes - 2)
    perms, leak = [], 0
    sent = set()  # Alice's sub-block parities already public; corrections touch only Bob

    def bisect(j, perm, lo, hi):
        nonlocal leak
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if (j, lo, mid) not in sent:
                sent.add((j, lo, mid))
                leak += 1
            if err[perm[lo:mid]].sum() & 1:
                hi = mid
            else:
                lo = mid
        return perm[lo]

    for i, k in enumerate(sizes):
        perm = rng.permutation(n) if i else np.arange(n)
        inv = np.empty(n, np.int64)
        inv[perm] = np.arange(n)
        perms.append((perm, inv, k))
        starts = np.arange(0, n, k)
        leak += len(starts)
        odd = [(i, int(s)) for s in np.flatnonzero(np.add.reduceat(err[perm], starts) & 1)]
        while odd:
            j, blk = odd.pop()
            pj, _, kj = perms[j]
            lo, hi = blk * kj, min((blk + 1) * kj, n)
            if not err[pj[lo:hi]].sum() & 1:
                continue
            pos = bisect(j, pj, lo, hi)
            err[pos] ^= 1
            b[pos] ^= 1
            for q, (pq, iq, kq) in enumerate(perms):
                bq = int(iq[pos] // kq)
                if q != j and err[pq[bq * kq : min((bq + 1) * kq, n)]].sum() & 1:
                    odd.append((q, bq))
    return b, leak
