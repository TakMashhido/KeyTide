"""Reference link, transmission schemes and count-level Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from .fading import GammaGamma, gamma_gamma_params, rytov_variance
from .finitekey import Link, Security, Source, cached_source, gain_threshold, key_length, shot_noise_gain_std


@dataclass(frozen=True)
class Scenario:
    wavelength: float = 850e-9
    distance: float = 3000.0
    cn2: float = 1e-14
    wind: float = 2.5
    aperture: float = 0.025
    pitch: float = 0.10
    beam_radius: float = 0.15  # 1/e^2 at the receiver
    extinction_db_km: float = 0.2
    optics: float = 0.5
    detector: float = 0.5
    y0_aperture: float = 5e-7
    e_mis: float = 0.01
    clock: float = 1e9
    sec: Security = field(default_factory=Security)

    @property
    def rytov(self) -> float:
        return rytov_variance(self.cn2, self.wavelength, self.distance)

    @property
    def tau_c(self) -> float:
        """Taylor frozen-flow coherence time sqrt(lambda L)/v."""
        return float(np.sqrt(self.wavelength * self.distance) / self.wind)

    def fading(self, aperture: float | None = None) -> GammaGamma:
        return GammaGamma(
            *map(float, gamma_gamma_params(self.rytov, aperture or self.aperture, self.wavelength, self.distance))
        )

    def eta_one(self, aperture: float | None = None, offset: float = 0.0) -> float:
        d, w = aperture or self.aperture, self.beam_radius
        cap = -np.expm1(-2 * (d / 2) ** 2 / w**2) * np.exp(-2 * offset**2 / w**2)
        return cap * self.optics * self.detector * 10 ** (-self.extinction_db_km * self.distance / 1e4)

    def offset(self, n_rx: int) -> float:
        """Distance of each receive aperture from the beam axis (line of 2, square of 4)."""
        return {1: 0.0, 2: self.pitch / 2, 4: self.pitch / np.sqrt(2)}[n_rx]

    def link(self, n_rx: int = 1, aperture: float | None = None, area_ratio: float | None = None) -> Link:
        if aperture:  # single larger aperture: background grows with area
            return Link(self.eta_one(aperture), self.y0_aperture * (aperture / self.aperture) ** 2, self.e_mis)
        return Link(n_rx * self.eta_one(offset=self.offset(n_rx)), n_rx * self.y0_aperture, self.e_mis)


SCHEMES = ("siso", "big", "prts", "split", "hop", "select")
LADDER = tuple(int(512 * 2 ** (k / 4)) for k in range(24))  # variable-length output levels, bits


@dataclass(frozen=True)
class Design:
    """One block design: J coherence slots, target length ell, N_T x N_R apertures."""

    sc: Scenario
    n_tx: int = 1
    n_rx: int = 1
    slots: int = 8
    ell: int = 2048
    scheme: str = "hop"
    src: Source | None = None
    cut: float = 0.0  # P-RTS slot-gain cut

    @property
    def pulses(self) -> float:
        return self.sc.clock * self.sc.tau_c * self.slots

    @cached_property
    def big_aperture(self) -> float | None:
        return self.sc.aperture * np.sqrt(self.n_rx) if self.scheme == "big" else None

    @cached_property
    def link(self) -> Link:
        return self.sc.link(self.n_rx, self.big_aperture)

    @cached_property
    def gg(self) -> GammaGamma:
        return self.sc.fading(self.big_aperture)

    @cached_property
    def source(self) -> Source:
        return self.src or cached_source("min_pulses", self.sc.sec, self.link, self.ell)

    @cached_property
    def g_th(self) -> float:
        return gain_threshold(self.source, self.sc.sec, self.link, self.pulses, self.ell)

    @property
    def branches(self) -> int:
        return self.slots * (1 if self.scheme in ("siso", "big") else self.n_tx * self.n_rx)

    def outage(self) -> float:
        """Exact P(G < g_th) for the hopping (or single-branch) schemes."""
        return self.gg.cdf_mean(self.g_th, self.branches) if np.isfinite(self.g_th) else 1.0

    @cached_property
    def shot(self) -> float:
        return shot_noise_gain_std(self.source, self.sc.sec, self.link, self.pulses, self.g_th)

    def outage_shot(self, nodes: int = 24) -> float:
        """P(G < g_th + sigma Z), Z standard normal: exact fading CDF smoothed by shot noise.

        Gauss-Hermite nodes are centred on the dominant z, so steep tails stay accurate.
        """
        if not np.isfinite(self.g_th):
            return 1.0
        x, w = np.polynomial.hermite_e.hermegauss(nodes)
        m, sg = self.branches, self.shot
        z0 = 0.0
        for _ in range(30):  # dominant point: z = d ln F / dz
            z0 = 0.5 * z0 + 0.5 * m * self.gg.tilt(self.g_th + sg * z0) * sg
        g = np.maximum(self.g_th + sg * (z0 + x), 1e-6)
        f = np.array([self.gg.cdf_mean(gi, m) for gi in g])
        return float(min((w * f * np.exp(-z0 * x - z0**2 / 2)).sum() / np.sqrt(2 * np.pi), 1.0))

    def with_(self, **kw) -> Design:
        return replace(self, **kw)

    # ---- variable-length output ----------------------------------------------------
    def ladder(self, levels=None) -> np.ndarray:
        """P(output >= ell_k) when the counts choose the largest certified level ell_k.

        The source stays fixed and eps_sec is split evenly over the levels, so the
        variable-length protocol is eps_sec-secure by the union bound.
        """
        levels = LADDER if levels is None else levels
        sec = replace(self.sc.sec, eps_sec=self.sc.sec.eps_sec / len(levels))
        sc, src = replace(self.sc, sec=sec), self.source
        ge = []
        for ell in levels:
            d = replace(self, sc=sc, ell=int(ell), src=src)
            ge.append(1 - d.outage_shot() if np.isfinite(d.g_th) else 0.0)
        return np.minimum.accumulate(np.clip(ge, 0, 1))

    def ladder_mc(self, rng, blocks: int, levels=None) -> np.ndarray:
        """Monte Carlo counterpart of ladder() (used for schemes without a closed form)."""
        levels = np.asarray(LADDER if levels is None else levels)
        sec = replace(self.sc.sec, eps_sec=self.sc.sec.eps_sec / len(levels))
        ell = key_length(self.source, sec, *self.counts(rng, blocks))
        return (ell[:, None] >= levels[None, :]).mean(0)

    # ---- count-level Monte Carlo -------------------------------------------------
    def slot_gains(self, rng, blocks: int) -> np.ndarray:
        """Per-pulse gain samples [block, slot, hop position]; hopping keeps the N_T axis."""
        nt, nr, j = self.n_tx, self.n_rx, self.slots
        if self.scheme in ("siso", "prts", "big"):
            return self.gg.sample(rng, (blocks, j, 1))
        x = self.gg.sample(rng, (blocks, j, nt, nr))
        if self.scheme == "hop":
            return x.mean(-1)
        if self.scheme == "select":  # best transmit aperture per slot from beacon CSI
            return x.mean(-1).max(-1, keepdims=True)
        if self.scheme == "split":  # one pulse over N_T mutually coherent beams
            ph = np.exp(2j * np.pi * rng.random(x.shape))
            return (np.abs((np.sqrt(x) * ph).sum(-2)) ** 2 / nt).mean(-1)[..., None]
        raise ValueError(self.scheme)

    def counts(self, rng, blocks: int):
        """Observed (n_X, m_X, n_Z, m_Z) per block; Poisson statistics in every class."""
        g = self.slot_gains(rng, blocks)
        used = g[..., 0] >= self.cut if self.scheme == "prts" else None
        s = -np.expm1(-np.array(self.source.mu) * self.link.eta * g[..., None])
        if used is not None:
            s = s * used[..., None, None]
            frac = used.mean(1)[:, None]
            s = s.mean((1, 2))
        else:
            frac, s = 1.0, s.mean((1, 2))
        y0, e = self.link.y0, self.link.e_mis
        right = 0.5 * y0 * frac + (1 - e) * (1 - y0) * s
        wrong = 0.5 * y0 * frac + e * (1 - y0) * s
        w = self.pulses * np.array(self.source.p)
        x, z = self.source.qx**2, (1 - self.source.qx) ** 2
        mx, mz = rng.poisson(w * x * wrong), rng.poisson(w * z * wrong)
        return mx + rng.poisson(w * x * right), mx, mz + rng.poisson(w * z * right), mz

    def simulate(self, rng, blocks: int, batch: int = 100_000) -> np.ndarray:
        """Boolean outage per block: the observed finite-key bound misses the target."""
        out = []
        while blocks > 0:
            n = min(blocks, batch)
            out.append(key_length(self.source, self.sc.sec, *self.counts(rng, n)) < self.ell)
            blocks -= n
        return np.concatenate(out)


@dataclass(frozen=True)
class Ledger:
    """Per-block key accounting in bits."""

    demand: int  # application bits per block
    pads_fail: int  # authentication bits spent by a block that fails
    pads_pass: int  # authentication bits spent by a block that passes
    cap: int  # volatile pool capacity

    @property
    def working(self) -> int:
        """Balance that must be present when a block starts: its demand and its tags."""
        return self.demand + self.pads_pass

    @property
    def usable(self) -> int:
        return self.cap - self.working

    def steps(self, ell: int) -> tuple[int, int]:
        """(debit of a failed block, net gain of a passed block) in bits."""
        return self.demand + self.pads_fail, ell - self.demand - self.pads_pass


GATED = (0, 2 * 128)  # two closing tags, only after the count test
PER_MESSAGE = (3 * 128, 6 * 128)  # one pad per message; failed blocks stop after message 3
