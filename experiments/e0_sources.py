"""E0: pre-computes every optimised source used by the other experiments (disk cache)."""

from common import SC, pmap

from keytide.finitekey import cached_source
from keytide.system import Design

LINKS = [("siso", 1), ("hop", 2), ("hop", 4), ("big", 2), ("big", 4)]


def work(a):
    kind, scheme, nr, v = a
    d = Design(SC, 1, nr, 6, 2048, scheme)
    return cached_source(kind, SC.sec, d.link, v)


if __name__ == "__main__":
    ells = [2048] + [int(1024 * 2 ** (k / 2)) for k in range(11)]
    jobs = [("min_pulses", s, nr, e) for s, nr in LINKS for e in ells]
    jobs += [("max_rate", s, nr, Design(SC, 1, nr, j, 2048, s).pulses) for s, nr in LINKS[:2] for j in range(3, 9)]
    r = pmap(work, jobs)
    print(len(r), "sources;", r[0], r[-1])
