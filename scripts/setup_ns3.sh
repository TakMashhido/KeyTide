#!/usr/bin/env bash
# Fetch and build ns-3.48 (first run) and compile the KeyTide simulator into it.
set -euo pipefail
ROOT="${KEYTIDE_CACHE:-$HOME/.cache/keytide}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT" && cd "$ROOT"
if [ ! -d ns-3.48 ]; then
  curl -fL --retry 3 -o ns348.tgz https://gitlab.com/nsnam/ns-3-dev/-/archive/ns-3.48/ns-3-dev-ns-3.48.tar.gz
  tar xzf ns348.tgz && mv ns-3-dev-ns-3.48 ns-3.48 && rm ns348.tgz
fi
[ -d tools ] || { uv venv -q tools && uv pip install -q -p tools/bin/python cmake ninja; }
export PATH="$ROOT/tools/bin:$PATH"
cd ns-3.48
cp "$HERE/ns3/keytide-sim.cc" scratch/keytide-sim.cc
[ -d cmake-cache ] || ./ns3 configure -G Ninja -d optimized --disable-python \
  --enable-modules=core,network,internet,point-to-point,applications,wifi,mobility,propagation,csma,flow-monitor
./ns3 build scratch/keytide-sim -j "${JOBS:-6}"
