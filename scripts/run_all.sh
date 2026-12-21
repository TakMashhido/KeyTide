#!/usr/bin/env bash
# Runs every experiment in dependency order, then draws the figures.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
export OMP_NUM_THREADS=1
run() { echo "== $*"; local tag="$1"; shift; uv run python "$@" | tee "../results/$tag.log"; }

run e0_sources e0_sources.py
run e1_photon e1_photon.py
run e2_outage e2_outage.py
run e3_waveoptics e3_waveoptics.py 960
run e4_exchange e4_exchange.py
run e6_puf e6_puf.py
run e8_benchmark e8_benchmark.py
run e5_provision e5_provision.py
run e9_bittrue e9_bittrue.py
for s in jam load demand; do run "e7_$s" e7_ns3.py "$s"; done
run e7_check e7_check.py
for a in cn2 km; do run "e10_$a" e10_sensitivity.py "$a"; done
for a in sweep pool; do run "e11_$a" e11_schemes.py "$a"; done
run e12_trials e12_trials.py
run e13_trace e13_trace.py
run e14_designs e14_methods.py designs
run e14_methods e14_methods.py eval
run e15_analysis e15_analysis.py
uv run python figures.py
