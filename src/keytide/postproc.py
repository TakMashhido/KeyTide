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


def toeplitz(bits: np.ndarray, ell: int, seed: np.ndarray) -> np.ndarray:
    """Two-universal Toeplitz hash to ell bits; seed has len(bits)+ell-1 bits."""
    c = fftconvolve(seed.astype(float), bits.astype(float))
    return (np.rint(c[len(bits) - 1 : len(bits) - 1 + ell]).astype(np.int64) & 1).astype(np.uint8)


def poly_mac(message: bytes, key: int, pad: int) -> int:
    """Polynomial-evaluation hash over GF(2^128) (GHASH field) encrypted with a one-time pad."""
    r = (1 << 128) | 0x87
    acc = 0
    msg = message + len(message).to_bytes(16, "big")
    msg = message.ljust(-(-len(message) // 16) * 16, b"\0") + msg[-16:]
    for i in range(0, len(msg), 16):
        acc ^= int.from_bytes(msg[i : i + 16], "big")
        prod, x, y = 0, acc, key
        while y:
            if y & 1:
                prod ^= x
            y >>= 1
            x <<= 1
            if x >> 128:
                x ^= r
        acc = prod
    return acc ^ pad


class CodeOffset:
    """Code-offset secure sketch with a BCH(n, k, t) code."""

    def __init__(self, n: int, k: int):
        self.code = galois.BCH(n, k)

    def sketch(self, w: np.ndarray, rng) -> np.ndarray:
        msg = galois.GF2(rng.integers(0, 2, (len(w), self.code.k), np.uint8))
        return w ^ np.asarray(self.code.encode(msg))

    def recover(self, w_noisy: np.ndarray, helper: np.ndarray):
        """Returns (recovered responses, per-word success flags)."""
        cw = galois.GF2((w_noisy ^ helper).astype(np.uint8))
        dec, nerr = self.code.decode(cw, output="codeword", return_errors=True)
        return np.asarray(dec) ^ helper, np.asarray(nerr) >= 0


def efficiency(leak: int, n: int, qber: float) -> float:
    return leak / (n * float(h2(qber)))
