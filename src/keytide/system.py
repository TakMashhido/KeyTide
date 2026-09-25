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
