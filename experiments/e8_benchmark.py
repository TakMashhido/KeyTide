"""E8: complete designs on the same link, latency limit, demand, pool and measured PUF."""

import numpy as np
from common import SC, ledger, load, pmap, save

from keytide.finitekey import cached_source
from keytide.reserve import bit_time, unlock_rate
from keytide.system import Design

DEMAND, CAP, J_MAX = 8000, 16384, 8  # bit/s, bits, coherence slots (162 ms)
CLEAR, BLOCK = 600.0, 0.2  # mean clear and blocked times, s
ELLS = [int(1024 * 2 ** (k / 2)) for k in range(0, 11)]
YEAR = 365.25 * 86400


def outage(a):
    scheme, nt, nr, j, ell, kind = a
    d = Design(SC, nt, nr, j, ell, scheme)
    if kind == "max_rate":
        d = d.with_(src=cached_source("max_rate", SC.sec, d.link, d.pulses))
    p = d.outage_shot() if np.isfinite(d.g_th) else 1.0
    return dict(scheme=scheme, nt=nt, nr=nr, j=j, ell=ell, kind=kind, p=min(max(p, 0.0), 1.0))


def books(r, gated):
    tb = r["j"] * SC.tau_c
    led = ledger(DEMAND, tb, gated, CAP)
    return tb, led, *led.steps(r["ell"])


def drift(r, gated):
    _, _, fail, gain = books(r, gated)
    return (1 - r["p"]) * gain - r["p"] * fail
