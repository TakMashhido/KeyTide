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

## Framework layers

| Layer | Module | What it does | Checked against |
|---|---|---|---|
| Channel | [`keytide.fading`](src/keytide/fading.py) | Gamma–Gamma fading, exact and bounded block outage | Monte Carlo, wave optics |
| Wave optics | [`keytide.waveoptics`](src/keytide/waveoptics.py) | split-step propagation through Kolmogorov phase screens | scintillation theory |
| Finite key | [`keytide.finitekey`](src/keytide/finitekey.py) | decoy-state BB84 bound of Lim *et al.*, source optimisation | photon-number-labelled ground truth |
| Link | [`keytide.system`](src/keytide/system.py), [`keytide.photon`](src/keytide/photon.py) | aperture schemes, count-level simulation, variable-length ladder | outage theory |
| Key pool | [`keytide.reserve`](src/keytide/reserve.py) | reserve law, exact Markov chains, PUF unlock rates | ledger simulation, ns-3 |
| Post-processing | [`keytide.postproc`](src/keytide/postproc.py) | Cascade, Toeplitz hashing, polynomial MAC over GF(2¹²⁸), BCH code-offset | bit-true blocks, forged tags |
| PUF root | [`keytide.puf`](src/keytide/puf.py) | SRAM PUF debiasing, entropy, fuzzy extractor | later power-ups of 84 boards |
| Network | [`ns3/keytide-sim.cc`](ns3/keytide-sim.cc), [`keytide.ns3`](src/keytide/ns3.py) | six-message protocol over TCP on IEEE 802.11n | exact pool chain |

## Installation

### Requirements

- **Python 3.11 or newer** and [**uv**](https://docs.astral.sh/uv/getting-started/installation/) (manages the virtual environment and the locked dependencies).
- Optional, for the network experiments: a C++23 compiler such as GCC 13 and about 250 MB of disk space for **ns-3.48**. The setup script fetches CMake and Ninja itself.
- Optional, for the PUF experiment: the CC-BY-4.0 data set [*SRAM-Based PUF Readouts*](https://doi.org/10.5281/zenodo.7529513) (Vinagrero *et al.*, *Scientific Data*, 2023).

### Set up

```bash
git clone https://github.com/TakMashhido/KeyTide.git
cd KeyTide
uv sync                      # creates .venv with the exact versions in uv.lock
uv run pytest                # 54 tests, about 10 s; the ns-3 test is skipped until ns-3 is built
```

### Optional: build ns-3

```bash
bash scripts/setup_ns3.sh    # downloads ns-3.48 into ~/.cache/keytide and compiles the KeyTide scenario
```

### Optional: PUF data

Download `crps.csv` and `sensors.csv` from [Zenodo](https://doi.org/10.5281/zenodo.7529513) and place them in `~/.cache/keytide/data/`.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `KEYTIDE_WORKERS` | `6` | worker processes for parallel experiments |
| `KEYTIDE_CACHE` | `~/.cache/keytide` | cache for optimised sources, ns-3 and data |
| `JOBS` | `6` | compile jobs for ns-3 |

## Quick start

```python
from keytide.system import Design, Scenario

sc = Scenario()  # 3-km, 850-nm reference link
d = Design(sc, n_tx=2, n_rx=2, slots=7, ell=16384, scheme="hop")
print(f"block {d.slots * sc.tau_c * 1e3:.0f} ms, fixed-length outage {d.outage_shot():.3g}")
print("P(variable-length output >= 8, 16, 24 kbit):", d.ladder((8192, 16384, 24576)).round(3))
```

Output:

```text
block 141 ms, fixed-length outage 0.379
P(variable-length output >= 8, 16, 24 kbit): [0.988 0.582 0.084]
```

A fixed 16-kbit block fails 38% of the time on this array, while the variable-length block still delivers at least 8 kbit in 98.8% of blocks.

Run one experiment and redraw its figures:

```bash
cd experiments
uv run python e14_methods.py designs   # fixed-length outage and variable-length ladder of every design
uv run python e14_methods.py eval      # six published methods, ablation and demand sweep
uv run python figures.py compare table # figures/compare.png and the LaTeX tables in results/
```

## Reproduce every result

```bash
bash scripts/run_all.sh
```

This runs every experiment in dependency order, writes JSON results and logs to `results/`, and draws every figure into `figures/`. Stored results are included, so `uv run python experiments/figures.py` redraws all figures without running any simulation.

| Script | Result |
|---|---|
| `e0_sources.py` | optimised decoy intensities and probabilities (cached) |
| `e1_photon.py` | finite-key bound against photon-level ground truth |
| `e2_outage.py` | finite-key outage, transmit and receive schemes |
| `e3_waveoptics.py` | wave-optics branches, spatial and temporal correlation |
| `e4_exchange.py` | reserve law and blockage ceiling |
| `e5_provision.py` | smallest pool and shortest block |
| `e6_puf.py` | entropy, reliability and unlock budget of 84 SRAM boards |
| `e7_ns3.py`, `e7_check.py` | ns-3 starvation, jamming and load against the exact chain |
| `e8_benchmark.py` | complete designs under fixed-length output |
| `e9_bittrue.py` | bit-true Cascade, privacy amplification and authentication |
| `e10_sensitivity.py` | turbulence strength and distance sweeps |
| `e11_schemes.py` | published authentication schemes on the same link |
| `e12_trials.py` | published field trials against the finite-key bound |
| `e13_trace.py` | one key-pool trace under both tag rules |
| `e14_methods.py` | six published methods, variable-length output and ablation |
| `e15_analysis.py` | checks of the variable-length credit bound and the blockage floor |
| `figures.py` | every figure and the LaTeX result tables |

## Results gallery

<table>
<tr>
<td width="50%"><img src="figures/outage.png" alt="Finite-key outage probability against block duration for several aperture arrays, transmit schemes and wave-optics validation"><br><b>Finite-key outage diversity.</b> Theory (lines) against photon-level Monte Carlo (markers), transmit schemes, and wave optics.</td>
<td width="50%"><img src="figures/exchange.png" alt="Exact mean starvation time against the reserve-law exponent, and the starvation exponent under Markov beam blockage"><br><b>Reserve law and blockage ceiling.</b> The starvation time follows one exponent over 200 decades; blockage caps it for any array.</td>
</tr>
<tr>
<td><img src="figures/analysis.png" alt="Variable-length key per block against fixed-length key and the spread-gain bound, and PUF unlocks against pool size with the blockage floor"><br><b>Variable length and the blockage floor.</b> The spread-gain bound and the closed-form floor against exact values.</td>
<td><img src="figures/system.png" alt="Measured SRAM PUF error rate and min-entropy, and ns-3 starvation rate against the exact pool chain"><br><b>Measured PUFs and ns-3.</b> Debiased SRAM cells, and ns-3 starvation against the exact chain.</td>
</tr>
<tr>
<td><img src="figures/pool.png" alt="Simulated key-pool level over time under count-gated and per-message authentication with a beam blockage"><br><b>One pool trace.</b> The same blocks billed with count gating and with per-message tags.</td>
<td><img src="figures/provision.png" alt="Smallest key pool and shortest block length for at most five PUF unlocks a year against application demand"><br><b>Provisioning.</b> Smallest pool and shortest block for at most five unlocks a year.</td>
</tr>
</table>

## Repository layout

```text
KeyTide/
├── src/keytide/        library: fading, wave optics, finite key, link, pool, post-processing, PUF, ns-3 bridge
├── experiments/        e0 … e15 experiment scripts and figures.py
├── ns3/                ns-3 scenario: six-message protocol over TCP on 802.11n
├── scripts/            run_all.sh (every result) and setup_ns3.sh (build ns-3)
├── results/            stored JSON results, logs and LaTeX tables
├── figures/            every figure as PDF and PNG
└── tests/              54 unit and integration tests
```

## Limitations

- All optical results are simulated. Wave optics checks the Gamma–Gamma law only to about 10⁻², and detector dead time, afterpulsing and pointing error are not modelled.
- PUF entropy is estimated against the best template attack we found, for one chip family. It is not a proof.
- The published methods run on this simulator, not on their own hardware.
- KeyTide is a research model. Do not use it to protect real data.

## Citation

If you use KeyTide, please cite the paper and the software. GitHub also reads [`CITATION.cff`](CITATION.cff).

```bibtex
@article{mondal_keytide,
  author  = {Mondal, Koustav Kumar and Das, Debasis and Fan, Chun-I and Karati, Arijit},
  title   = {Key Reserves Are Diversity: Finite-Key Outage and Starvation in {PUF}-Anchored {MIMO} Free-Space {QKD}},
  journal = {IEEE Transactions on Communications},
  note    = {Under review},
  year    = {2026}
}
```

## Contact

Questions and bug reports: open an issue, or write to research@koustavmondal.com.

## License

[MIT](LICENSE). The SRAM PUF data set is © its authors and licensed CC-BY-4.0.
