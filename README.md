<div align="center">

# KeyTide

### Finite-key outage, key-reserve starvation and PUF provisioning for MIMO free-space quantum key distribution (QKD)

[![Tests](https://github.com/TakMashhido/KeyTide/actions/workflows/tests.yml/badge.svg)](https://github.com/TakMashhido/KeyTide/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![ns-3.48](https://img.shields.io/badge/network-ns--3.48-0072B2)](https://www.nsnam.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-009E73)](LICENSE)

**How long does a turbulent free-space QKD link run before its stored authentication key runs out, and how do you make that time years instead of hours?**

[Key results](#key-results) · [How it works](#how-it-works) · [Installation](#installation) · [Reproduce the paper](#reproduce-every-result) · [Gallery](#results-gallery) · [Citation](#citation)

<img src="figures/compare.png" alt="KeyTide compared with six published QKD methods: net key rate against PUF unlocks, authentication cost against demand, key yield per pulse and block time against field trials" width="100%">

</div>

---

## What is KeyTide?

**KeyTide** is an open-source Python and ns-3 simulation framework for **free-space optical (FSO) quantum key distribution** links with several transmit and receive apertures (**MIMO**). It models the whole chain that decides whether such a link stays up:

- **atmospheric turbulence** (Gamma–Gamma fading, split-step wave optics) and **beam blockage**;
- **finite-key decoy-state BB84** blocks with security bounds computed from photon counts;
- the **authentication key pool** that every block draws from and that only successful blocks refill;
- a **physical unclonable function (PUF)** root secret, built from measured **SRAM PUF** data, which re-seeds the pool when it runs dry and can be read only a few times.

Each QKD block spends key on authentication. It earns key only if enough photons arrive to pass the finite-key test. When the store empties, the terminal must unlock its PUF, and a PUF supports only 7 to 13 unlocks. KeyTide computes how often this happens. It also implements the two protocol changes that make it rare: **count-gated authentication** and **variable-length key output**.

KeyTide accompanies the paper *Key Reserves Are Diversity: Finite-Key Outage and Starvation in PUF-Anchored MIMO Free-Space QKD* (under review at *IEEE Transactions on Communications*).

## Key results

On a 3-km, 850-nm link serving 8 kb/s with a 16-kbit key pool, and beam blockages of 0.2 s every 600 s, six published methods were run on the same simulator. Each method kept its own array, authentication cost and fixed key length. Each also got the better of its own block-design rule and ours.

| Array | Method | Key length | Needs CSI | Net key rate (kb/s) | PUF unlocks / year | Pool for ≤5 unlocks/yr (kbit) | PUF life (years) |
|---|---|:-:|:-:|--:|--:|--:|--:|
| 1×1 | Real-time selection (Wang *et al.* 2018) | fixed | no | 18.1 | 241 | 26.0 | 0.05 |
| 1×1 | Full-burn pool (Le *et al.* 2026) | fixed | no | 14.4 | 1.1 × 10⁴ | 42.5 | 0.001 |
| 1×1 | One key per round (De Lazzari *et al.* 2026) | fixed | no | 21.7 | 88.3 | 22.5 | 0.15 |
| 1×1 | Post-quantum signatures† (Giestinhas & Spiller 2025) | fixed | no | 18.7 | 12.9 | 18.2 | 1.01 |
| 1×1 | **KeyTide** | **variable** | no | **49.8** | **13.4** | **18.3** | **0.97** |
| 1×2 | Receiver diversity (Yuan & Cheng 2020) | fixed | no | 49.7 | 206 | 25.0 | 0.06 |
| 1×2 | **KeyTide** | **variable** | no | **106.7** | **10.5** | **17.9** | **1.24** |
| 2×2 | CSI-based MIMO (Kumar *et al.* 2025)‡ | fixed | **yes** | 105.7 | 202 | 25.0 | 0.06 |
| 2×2 | **KeyTide** | **variable** | no | **107.3** | **10.5** | **17.7** | **1.24** |

† Computational security only; every other method is information-theoretically secure. ‡ Modelled by per-interval selection of the strongest transmit aperture.

- **Net key rate.** On one aperture, KeyTide delivers 2.3 to 3.5 times the net key rate of the information-theoretic methods, with 6.6 to 800 times fewer PUF unlocks.
- **No CSI.** On a 2×2 array it beats a CSI-based MIMO method on rate, without channel state information, and with 19 times fewer unlocks.
- **PUF life.** A PUF root that a throughput-optimal single-aperture design would exhaust in about **two hours** lasts about **a year**.
- **Honest floor.** Fixed-length signatures need 4% fewer unlocks on one aperture, but at 38% of KeyTide's rate and with computational security. Beam blockage sets this floor for every scheme that spends nothing on failed blocks.

All numbers come from `results/e14_methods.json` and can be regenerated with one command (see [below](#reproduce-every-result)).

## How it works

KeyTide is built on four results, each checked numerically in the repository.

**1. A finite-key block fails like an outage, with diversity.** A decoy-state block depends on the channel only through its block-averaged gain $\bar G$, and it fails when $\bar G$ falls below a threshold $g_{\rm th}$. Sending successive pulses from different apertures (*aperture hopping*) gives, for Gamma–Gamma fading with $b=\min(\alpha,\beta)$ and $M=N_{\rm T}N_{\rm R}J$ branches,

$$P_{\rm out}\le\frac{[a\,\Gamma(b)]^{M}}{\Gamma(bM+1)}\,(M g_{\rm th})^{bM},$$

a diversity order of $bN_{\rm T}N_{\rm R}J$, without channel state information.

**2. The key pool is a random walk, and its starvation time obeys a reserve law.** With usable reserve $r$ in units of the failure debit and Lundberg root $\theta$,

$$\Pr(T\le K)\le K e^{-\theta r},\qquad \ln\mathbb E T\ \gtrsim\ N_{\rm T}N_{\rm R}\,\frac{T_{\rm res}}{\tau_c}\,I(g_{\rm th}),$$

so stored key and apertures can be traded for each other. Beam blockage caps the exponent at $T_{\rm res}/\tau_{\rm B}$ for any array.

**3. Variable-length output harvests the spread that fading creates.** If the counts choose the key length from a geometric ladder with ratio $\rho$, the expected credit of a block satisfies, for every fixed length $\ell$,

$$\mathbb E\,\ell_{k^\star}\ \ge\ \frac{G(\ell)-\ell_0/\ell}{\rho}\ \ell\,\Pr(L\ge\ell),$$

where the *spread gain* $G(\ell)$ is the certified length of a passing block relative to $\ell$. It is secure by a union bound over the ladder, and it never shortens the time to starvation.

**4. Blockage sets a floor, and count gating lowers it.** For any turbulence and any pool level, with $q=e^{-T_{\rm b}/\tau_{\rm B}}$ and failure debit $d=DT_{\rm b}+a_{\rm f}$,

$$R_{\rm u}\ \ge\ \frac{\pi_{\rm c}\,c_{\rm b}\,q^{\lfloor C/d\rfloor}}{1-q^{m_{\rm u}}}.$$

Tagging failed blocks raises $d$, so it multiplies the necessary reserve by $1+a_{\rm f}/(DT_{\rm b})$. **Count gating** sends authentication tags only after the public counts pass, so failed blocks cost no key and the security parameter is unchanged.
