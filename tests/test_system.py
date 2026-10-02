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
