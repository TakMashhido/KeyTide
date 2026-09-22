"""Split-step wave-optics check of the branch model (von Karman phase screens).

Propagates the actual diverging beam through turbulence and records the power in
25 mm apertures, for shifted transmitters and wind-shifted screens.
"""

from __future__ import annotations

import numpy as np
from scipy import fft

from .system import Scenario


class SplitStep:
    def __init__(self, sc: Scenario, n=1024, dx=1.2e-3, screens=10, outer=10.0, inner=3e-3):
        self.sc, self.n, self.dx, self.m = sc, n, dx, screens
        self.k = 2 * np.pi / sc.wavelength
        self.dz = sc.distance / screens
        c = (np.arange(n) - n // 2) * dx
        self.x, self.y = np.meshgrid(c, c, indexing="ij")
        f = 2 * np.pi * fft.fftfreq(n, dx)
        kx, ky = np.meshgrid(f, f, indexing="ij")
        k2 = kx**2 + ky**2
        self.h = np.exp(-0.5j * self.dz / 2 / self.k * k2).astype(np.complex64)
        self.psd = lambda q2: (
            0.033 * sc.cn2 * np.exp(-q2 / (5.92 / inner) ** 2) / (q2 + (2 * np.pi / outer) ** 2) ** (11 / 6)
        )
        dk = 2 * np.pi / (n * dx)
        amp = np.sqrt(2 * np.pi * self.k**2 * self.dz * self.psd(k2)) * dk
        amp[0, 0] = 0
        self.amp = amp.astype(np.float32)
        self.dk = dk
        r = np.hypot(self.x, self.y) / (n * dx / 2)
        self.edge = np.exp(-((r / 0.92) ** 16)).astype(np.float32)

    def screens(self, rng):
        """Independent screens; real and imaginary parts of one FFT give two of them."""
        n, out = self.n, []
        while len(out) < self.m:
            c = np.empty((n, n), np.complex64)
            c.real, c.imag = rng.standard_normal((2, n, n), np.float32)
            c = fft.ifft2(c * self.amp) * (n * n)
            out += [c.real + self._subharmonics(rng), c.imag + self._subharmonics(rng)]
        return out[: self.m]

    def _subharmonics(self, rng):
        """Large-scale (tilt) content below the grid fundamental, as separable products."""
        x = self.x[:, 0]
        ph = np.zeros((self.n, self.n), np.float32)
        q = np.array([-1, 0, 1])
        for p in range(1, 4):
            d = self.dk / 3**p
            k2 = (q[:, None] ** 2 + q[None] ** 2) * d * d
            a = np.sqrt(2 * np.pi * self.k**2 * self.dz * self.psd(k2)) * d
            a[1, 1] = 0
            z = (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))) * a
            e = np.exp(1j * d * q[:, None] * x[None])
            ph += ((e.T @ z) @ e).real.astype(np.float32)
        return ph

    def power(self, screens, tx_offset: float, rx: list[tuple[float, float]]):
        """Aperture powers at rx positions for a transmitter shifted by tx_offset, aimed at the origin."""
        w0 = self.sc.wavelength * self.sc.distance / (np.pi * self.sc.beam_radius)
        u = np.exp(
            -((self.x - tx_offset) ** 2 + self.y**2) / w0**2 - 1j * self.k * tx_offset / self.sc.distance * self.x
        ).astype(np.complex64)
        for ph in screens:
            u = fft.ifft2(fft.fft2(u) * self.h)
            u = u * (np.cos(ph) + 1j * np.sin(ph))
            u = fft.ifft2(fft.fft2(u) * self.h) * self.edge
        i = np.abs(u) ** 2
        a = self.sc.aperture / 2
        return [float(i[(self.x - p) ** 2 + (self.y - q) ** 2 <= a * a].sum()) for p, q in rx]
