"""E13: one simulated pool trace; the same blocks are billed under both tag rules."""

import numpy as np
from common import SC, ledger, load, save

from keytide.system import Design

DEMAND, CAP, STOP, BLOCKED = 8000, 16384, 24.0, (12.0, 13.6)  # bit/s, bits, s, s

if __name__ == "__main__":
    d = Design(SC, 1, 1, 7, 2896, "siso")
    tb, puf = 7 * SC.tau_c, load("e6_puf")["designs"]["4"]["ell"]
    n = int(STOP / tb)
    t = np.arange(n) * tb
    fail = d.simulate(np.random.default_rng(11), n)
    blocked = (t + tb > BLOCKED[0]) & (t < BLOCKED[1])
    out = dict(tb=tb, cap=CAP, blocked=BLOCKED, t=t, fail=(fail | blocked), turb=(fail & ~blocked), working=0)
    for name, gated in (("gated", True), ("per_message", False)):
        led = ledger(DEMAND, tb, gated, CAP)
        level, trace, unlocks = CAP, [], []
        for x, o in zip(t, fail | blocked, strict=True):
            trace.append(level)
            level -= led.demand + (led.pads_fail if o else led.pads_pass)
            while level < 0:
                level += puf
                unlocks.append(x)
            level = level if o else min(CAP, level + d.ell)
        out[name] = dict(level=trace, unlocks=unlocks, working=led.working)
        print(name, "min level", min(trace), "unlocks", len(unlocks), "working balance", led.working)
    save("e13_trace", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()})
    print("turbulence failures", int(out["turb"].sum()), "blocked blocks", int(blocked.sum()), "of", n)
