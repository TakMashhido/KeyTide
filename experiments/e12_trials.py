"""E12: published field trials against the finite-key bound and block times of this work.

Trial values are copied from the cited papers. `loss` is the channel loss before the receiver
as stated there, `clock` the pulse rate in Hz, `skr` the finite-key rate in bit/s and `block`
the acquisition time of one post-processing block in s (None where no number is given).
"""

import numpy as np
from common import SC, load, pmap, save

from keytide.finitekey import Link, cached_source, key_at_gain

RX = SC.optics * SC.detector
TRIALS = [
    dict(key="grande26", loss=19.7, clock=1e8, skr=11.17e3, block=116.4, medium="fso"),  # 18.9 km, Sec. 4
    dict(key="cocchi25", loss=16.0, clock=595e6, skr=40e3, block=None, medium="fso"),  # 500 m, Sec. 3
    dict(key="cocchi25", loss=7.0, clock=595e6, skr=793e3, block=None, medium="fso"),  # 50 m, Sec. 3
    *(
        dict(key="teixeira26", loss=a, clock=15e6, skr=r * 1e3, block=t, medium="fibre")  # Table 2
        for a, t, r in (
            (1.33, 0.293, 269),
            (4.76, 0.589, 117),
            (10.21, 1.918, 29.1),
            (16.68, 9.32, 6.91),
            (24.82, 41.5, 1.09),
        )
    ),
]


def bound(a):
    n, loss = a
    link = Link(RX * 10 ** (-loss / 10), SC.y0_aperture, SC.e_mis)
    k = float(key_at_gain(cached_source("max_rate", SC.sec, link, n), SC.sec, link, n))
    return dict(pulses=n, loss=loss, per_pulse=k / n)


if __name__ == "__main__":
    curves = pmap(bound, [(n, float(x)) for n in (1.4e8, 1.164e10) for x in np.arange(1, 33, 2)])
    ours = []
    for r in load("e8_benchmark")["rows"]:
        if r["name"] in ("KeyTide 1x1", "KeyTide 2x2"):
            loss = -10 * np.log10(SC.link(r["nr"]).eta / RX)
            ours.append(
                dict(name=r["name"], loss=loss, clock=SC.clock, skr=(1 - r["p"]) * r["ell"] / r["tb"], block=r["tb"])
            )
    save("e12_trials", dict(trials=TRIALS, bound=curves, ours=ours))
    for x in (*TRIALS, *ours):
        w = "" if x["block"] is None else f"block={x['block']:.3g}s  demand at 8 kb/s={8 * x['block']:.3g} kbit"
        print(f"{x.get('key', x.get('name')):12s} {x['loss']:5.1f} dB  {x['skr'] / x['clock']:.2e} bit/pulse  {w}")
    for x in curves:
        if x["loss"] in (19.0, 21.0):
            print(x)
