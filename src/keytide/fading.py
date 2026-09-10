"""Gamma-Gamma scintillation: parameters, sampling, exact block-gain CDF, bounds.

A block sees M = N_T * N_R * J independent unit-mean branch gains X_i; the
finite-key outcome depends on their average G = mean(X_i) (Lemma 1 in the paper).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, kv, roots_genlaguerre


def rytov_variance(cn2: float, wavelength: float, distance: float) -> float:
    """Spherical-wave Rytov variance beta_0^2 = 0.5 Cn2 k^(7/6) L^(11/6)."""
    k = 2 * np.pi / wavelength
    return 0.5 * cn2 * k ** (7 / 6) * distance ** (11 / 6)


def gamma_gamma_params(beta02: float, aperture: float, wavelength: float, distance: float):
    """Spherical-wave (alpha, beta) with aperture averaging (Andrews & Phillips).

    A beam that diverges from a millimetre waist is a spherical wave at the receiver.
    """
    k = 2 * np.pi / wavelength
    d2 = k * aperture**2 / (4 * distance)
    s = beta02
    ln_x = 0.49 * s / (1 + 0.18 * d2 + 0.56 * s ** (6 / 5)) ** (7 / 6)
    ln_y = 0.51 * s * (1 + 0.69 * s ** (6 / 5)) ** (-5 / 6) / (1 + 0.90 * d2 + 0.62 * d2 * s ** (6 / 5))
    return 1 / np.expm1(ln_x), 1 / np.expm1(ln_y)


@dataclass(frozen=True)
class GammaGamma:
    """Unit-mean Gamma-Gamma law X = U V with U~Gamma(alpha), V~Gamma(beta)."""

    alpha: float
    beta: float
    nodes: int = 48

    @property
    def b(self) -> float:
        """Per-branch diversity exponent."""
        return min(self.alpha, self.beta)

    @property
    def log_a(self) -> float:
        """log of a in f(x) <= a x^(b-1), tight as x -> 0."""
        nu = abs(self.alpha - self.beta)
        return gammaln(nu) + self.b * np.log(self.alpha * self.beta) - gammaln(self.alpha) - gammaln(self.beta)

    @property
    def scintillation(self) -> float:
        return 1 / self.alpha + 1 / self.beta + 1 / (self.alpha * self.beta)

    def pdf(self, x):
        a, b = self.alpha, self.beta
        x = np.asarray(x, float)
        lg = np.log(2) + (a + b) / 2 * np.log(a * b) - gammaln(a) - gammaln(b)
        return np.exp(lg + ((a + b) / 2 - 1) * np.log(x)) * kv(a - b, 2 * np.sqrt(a * b * x))

    def sample(self, rng: np.random.Generator, size):
        return rng.gamma(self.alpha, 1 / self.alpha, size) * rng.gamma(self.beta, 1 / self.beta, size)

    @cached_property
    def _quad(self):
        # Integrate over the larger-shape factor; the smaller one is done in closed form.
        big = max(self.alpha, self.beta)
        x, w = roots_genlaguerre(self.nodes, big - 1)
        return x / big, w / w.sum()

    def mgf(self, s):
        """E[exp(-s X)] for Re(s) >= 0 (vectorised, complex allowed)."""
        u, w = self._quad
        s = np.asarray(s)
        return (w * (1 + s[..., None] * u / self.b) ** (-self.b)).sum(-1)

    def tilt(self, g: float) -> float:
        """Saddle point s*(g) >= 0 of the Cramer rate for the lower tail."""
        if g >= 1:
            return 0.0
        u, w = self._quad

        def mean(ls):
            t = 1 + np.exp(ls) * u / self.b
            return (w * u * t ** (-self.b - 1)).sum() / (w * t ** (-self.b)).sum() - g

        return float(np.exp(brentq(mean, -25, 25, xtol=1e-12)))

    def rate(self, g: float) -> float:
        """Cramer rate I(g) = sup_s {-s g - ln E e^{-sX}} (lower tail)."""
        if g >= 1:
            return 0.0
        s = self.tilt(g)
        return float(-s * g - np.log(self.mgf(np.array(s))))

    def cdf_mean(self, g: float, m: int, n: int = 1000) -> float:
        """P(mean of m i.i.d. branches < g), by quadrature through the saddle point.

        Integrating along Re(s)=s* keeps *relative* accuracy deep in the tail.
        """
        flip = g >= 1
        c = self.tilt(min(g, 0.97)) if not flip else self.tilt(0.97)
        x = m * g
        scale = max(c, 1.0) / np.sqrt(m)
        v = (np.arange(n) + 0.5) / n
        t = scale * np.sinh(8.0 * v)  # dense near the saddle, reaches far out
        dt = scale * 8.0 * np.cosh(8.0 * v) / n
        s = c + 1j * t
        val = np.exp(m * np.log(self.mgf(s)) + s * x) / s
        return float(np.clip((val.real * dt).sum() / np.pi, 0.0, 1.0))

    def log_outage_bound(self, g: float, m: int) -> float:
        """ln of the closed-form bound of Theorem 1 (valid for every g>0)."""
        b = self.b
        return m * (self.log_a + gammaln(b)) + b * m * np.log(m * g) - gammaln(b * m + 1)

    def log_chernoff(self, g: float, m: int) -> float:
        return -m * self.rate(g)

    def log_bahadur_rao(self, g: float, m: int) -> float:
        """Refined tail: Chernoff exponent plus the Bahadur-Rao prefactor (g<1)."""
        s = self.tilt(g)
        u, w = self._quad
        t = 1 + s * u / self.b
        w0 = w * t ** (-self.b)
        m2 = (w * u**2 * (1 + 1 / self.b) * t ** (-self.b - 2)).sum() / w0.sum()
        var = m2 - g**2
        return -m * self.rate(g) - 0.5 * np.log(2 * np.pi * m * var) - np.log(s)
