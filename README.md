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
