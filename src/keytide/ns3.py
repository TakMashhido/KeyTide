"""Runs the compiled ns-3 simulator with parameters taken from a Python design."""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("KEYTIDE_CACHE", Path.home() / ".cache/keytide")) / "ns-3.48/build"
EXE = ROOT / "scratch/ns3.48-keytide-sim-optimized"
MODES = {"per_message": 0, "gated": 1, "pqc": 2}


def source_args(src, sec):
    return dict(
        mu1=src.mu[0],
        mu2=src.mu[1],
        mu3=src.mu[2],
        p1=src.p[0],
        p2=src.p[1],
        qx=src.qx,
        epsSec=sec.eps_sec,
        epsCor=sec.eps_cor,
        fec=sec.f_ec,
    )


def design_args(d):
    return dict(
        nTx=d.n_tx,
        nRx=d.n_rx,
        slots=d.slots,
        tauC=d.sc.tau_c,
        alpha=d.gg.alpha,
        beta=d.gg.beta,
        eta=d.link.eta,
        y0=d.link.y0,
        eMis=d.link.e_mis,
        clock=d.sc.clock,
        ell=d.ell,
        **source_args(d.source, d.sc.sec),
    )


def run(**kw) -> str:
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / "lib"))
    args = [str(EXE)] + [f"--{k}={v:.17g}" if isinstance(v, float) else f"--{k}={v}" for k, v in kw.items()]
    return subprocess.run(args, env=env, check=True, capture_output=True, text=True).stdout


def run_many(jobs: list[dict], workers=10) -> list[dict]:
    with ThreadPoolExecutor(workers) as ex:
        return [json.loads(o) for o in ex.map(lambda j: run(**j), jobs)]
