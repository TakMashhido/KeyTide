"""End-to-end checks: photon-level security bound, post-processing, PUF coding, ns-3 agreement."""

import numpy as np
import pytest

from keytide import ns3
from keytide.finitekey import Security, Source, key_length
from keytide.photon import bound_length, ideal_length, labelled_blocks
from keytide.postproc import CodeOffset, cascade, poly_mac, toeplitz
from keytide.puf import bch_table, reserve_design
from keytide.system import GATED, PER_MESSAGE, Design, Ledger, Scenario

SRC = Source((0.7, 0.2, 2e-4), (0.12, 0.56, 0.32), 0.63)
SC = Scenario()


def test_finite_key_bound_never_exceeds_ground_truth():
    d = Design(SC, 2, 1, 6, 2048, "hop", SRC)
    obs, s0, s1, c1 = labelled_blocks(d, np.random.default_rng(0), 20_000)
    lb = bound_length(d, obs)
    assert (lb > 0).mean() > 0.5
    assert (lb <= ideal_length(d, obs, s0, s1, c1))[lb > 0].all()


@pytest.mark.parametrize("nt,nr,j", [(1, 1, 6), (2, 1, 6), (2, 2, 4)])
def test_outage_theory_matches_counts(nt, nr, j):
    d = Design(SC, nt, nr, j, 2048, "hop", SRC)
    n = 150_000
    mc = d.simulate(np.random.default_rng(3), n).mean()
    assert d.outage_shot() == pytest.approx(mc, abs=5 * np.sqrt(mc / n) + 0.04 * mc)


def test_ledger_charges_pads_only_on_success_when_gated():
    assert Ledger(1000, *GATED, 8192).steps(2048) == (1000, 792)
    assert Ledger(1000, *PER_MESSAGE, 8192).steps(2048) == (1384, 280)


def test_cascade_corrects_and_respects_budget():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, 30_000, np.uint8)
    b = a ^ (rng.random(a.size) < 0.012).astype(np.uint8)
    fixed, leak = cascade(a, b, 0.012, rng)
    q = (a != b).mean()
    assert (fixed == a).all()
    assert leak <= Security().f_ec * a.size * (-q * np.log2(q) - (1 - q) * np.log2(1 - q))


def test_toeplitz_matches_definition_and_is_linear():
    rng = np.random.default_rng(4)
    x, y = rng.integers(0, 2, (2, 500), np.uint8)
    s = rng.integers(0, 2, 500 + 63, np.uint8)
    t = np.array([[s[499 + i - j] for j in range(500)] for i in range(64)])
    assert (toeplitz(x, 64, s) == t @ x % 2).all()
    assert (toeplitz(x ^ y, 64, s) == toeplitz(x, 64, s) ^ toeplitz(y, 64, s)).all()


def test_mac_detects_changes():
    k, p = 0x1234567890ABCDEF << 32, 0xFEDCBA
    t = poly_mac(b"transcript" * 9, k, p)
    assert t == poly_mac(b"transcript" * 9, k, p)
    assert len({t, poly_mac(b"transcripT" * 9, k, p), poly_mac(b"transcript" * 9 + b"\0", k, p)}) == 3


def test_bch_parameters_and_sketch():
    tab = {t: k for _, k, t in bch_table(10)}
    assert (tab[1], tab[2], tab[5]) == (1013, 1003, 973)  # standard BCH table, n = 1023
    d = reserve_design(0.026, 0.85)
    rng = np.random.default_rng(5)
    co = CodeOffset(127, 64)
    w = rng.integers(0, 2, (4, 127), np.uint8)
    h = co.sketch(w, rng)
    e = np.zeros_like(w)
    e[:, rng.choice(127, 10, replace=False)] = 1
    rec, ok = co.recover(w ^ e, h)
    assert ok.all() and (rec == w).all() and d["ell"] > 0


@pytest.mark.skipif(not ns3.EXE.exists(), reason="run scripts/setup_ns3.sh first")
def test_cpp_and_python_finite_key_agree():
    rng = np.random.default_rng(6)
    for _ in range(5):
        c = [rng.integers(2000, 90000, 3), rng.integers(20, 400, 3), rng.integers(2000, 40000, 3), rng.integers(20, 200, 3)]
        cpp = float(ns3.run(counts=",".join(str(float(x)) for v in c for x in v), **ns3.source_args(SRC, Security())))
        assert cpp == pytest.approx(float(key_length(SRC, Security(), *c)), rel=1e-9, abs=1e-6)


def test_unlock_rate_mix_matches_binary_chain():
    from keytide.reserve import unlock_rate, unlock_rate_mix
    from keytide.system import Ledger

    led = Ledger(900, 0, 256, 8192)
    p, q = [0.1, 1.0], [[0.99, 0.01], [0.3, 0.7]]
    ref = unlock_rate(p, q, led, 2048, 1380, unit=32)
    mix = unlock_rate_mix([(p, 0, 900), ([0.9, 0.0], 2048, 900 + 256)], q, 8192, 1380, unit=32)
    assert abs(mix - ref) <= 1e-9 + 1e-6 * ref


def test_ladder_matches_monte_carlo():
    import numpy as np

    from keytide.system import Design, Scenario

    d = Design(Scenario(), 1, 1, 7, 2896, "siso")
    lv = (2896, 6888)
    got = d.ladder(lv)
    mc = d.ladder_mc(np.random.default_rng(5), 100_000, lv)
    assert np.all(np.abs(got - mc) < 0.01)
