"""E15: numerical checks of Theorem 4 (variable-length credit) and Proposition 3 (blockage floor).

Theorem 4: E[credit] >= (G(l) - l_0/l) / rho * l P(L >= l) for every fixed length l, where
G(l) = E[min(L_K, l_top) | L >= l] / l is the spread gain, L the key length at eps_s and
L_K at eps_s/K. Proposition 3: PUF unlocks per block >= pi_c c_b q^floor(C/d) / (1 - q^m_u),
with q = exp(-T_b/tau_B), d the debit of a failed block and m_u = floor(L_u/d) + 1.
"""

from dataclasses import replace

import numpy as np
from common import SC, load, save
from e8_benchmark import BLOCK, CLEAR, YEAR
from e11_schemes import SCHEMES
from e14_methods import design, score

from keytide.finitekey import key_length
from keytide.system import LADDER, Design

L = np.array(LADDER)
RHO = 2**0.25
ELLS = [int(1024 * 2 ** (k / 2)) for k in range(0, 9)]


def credit_check(name, nt, nr, scheme, j, ell, blocks=300_000):
    d = Design(SC, nt, nr, j, ell, scheme)
    sec = replace(SC.sec, eps_sec=SC.sec.eps_sec / len(L))
    c = d.counts(np.random.default_rng(4), blocks)
    le, lk = key_length(d.source, SC.sec, *c), key_length(d.source, sec, *c)
    k = np.searchsorted(L, lk, side="right") - 1
    vl = float(np.where(k >= 0, L[np.clip(k, 0, len(L) - 1)], 0).mean())
    rows = []
    for f in ELLS:
        ok = le >= f
        if not ok.any():
            continue
        g = float(np.minimum(lk[ok], L[-1]).mean() / f)
        fixed = f * ok.mean()
        rows.append(dict(design=name, ell=f, fixed=fixed, G=g, bound=(g - L[0] / f) / RHO * fixed, vl=vl))
        print(f"{name} l={f:6d} fixed={fixed:7.0f} G={g:5.2f} bound={rows[-1]['bound']:7.0f} VL={vl:7.0f}")
    cost = le - lk
    return rows, dict(design=name, median_cost=float(np.median(cost[le > 0])), no_key=float((lk < L[0]).mean()))


def floor_check(puf):
    x = design(("siso11", "min_pulses", 7, 2896))
    tb, demand = 7 * SC.tau_c, 8000
    cb, bc = -np.expm1(-tb / CLEAR), -np.expm1(-tb / BLOCK)
    q, pi_c = np.exp(-tb / BLOCK), bc / (bc + cb)
    rows = []
    for name, vl, auth in (
        ("gated", False, SCHEMES["gated"]),
        ("gated_vl", True, SCHEMES["gated"]),
        ("per_message", False, SCHEMES["per_message"]),
    ):
        d = int(np.ceil(demand * tb)) + auth[0]
        m_u = puf // d + 1
        for cap in range(8192, 32769, 2048):
            exact = score((x, vl, auth, demand, cap, 64, puf))["unlocks_year"]
            floor = YEAR / tb * pi_c * cb * q ** (cap // d) / (1 - q**m_u)
            rows.append(dict(case=name, cap=cap, exact=exact, floor=floor))
            print(f"{name:12s} C={cap:5d} exact={exact:9.3g} floor={floor:9.3g} ratio={exact / floor:5.2f}")
    return rows


if __name__ == "__main__":
    credit, costs = [], []
    for args in (("1x1", 1, 1, "siso", 8, 4096), ("2x2", 2, 2, "hop", 7, 16384)):
        r, c = credit_check(*args)
        credit += r
        costs.append(c)
        print(c)
    save("e15_analysis", dict(credit=credit, costs=costs, floor=floor_check(load("e8_benchmark")["puf"])))
