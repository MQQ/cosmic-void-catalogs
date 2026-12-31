#!/bin/bash
# Installs the public void finders on Ubuntu 24.04. Only benchmark/ needs them.
#   setup/install-ubuntu.sh           Python packages, pyVIDE, exodus, BitVF, REVOLVER, DIVE, AVISM, VAST
#   setup/install-ubuntu.sh versus    adds VERSUS, which needs MPI and takes longer to build
#   setup/install-ubuntu.sh read      clones the finders whose source was read but not run (works on a Mac too)
# Finders are fetched at the versions in setup/finders.txt. The prototype alone needs none of this: see prototype/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."        # env/, finders/ and build/ go in the top folder
ROOT=$PWD
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
apt_get() { $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$@" > /dev/null; }
say() { echo "== $*"; }
get() {   # clone finders/<name> at the tested version
  [ -d "finders/$1/.git" ] && return 0
  local url sha
  read -r url sha < <(awk -v n="$1" '$1==n{print $2,$3}' setup/finders.txt)
  git init -q "finders/$1"
  git -C "finders/$1" fetch -q --depth 1 "$url" "$sha"
  git -C "finders/$1" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
pip_() { uv pip install -q --python "$ROOT/env/bin/python" "$@"; }

if [ "${1:-}" = read ]; then
  for f in $(awk '$4=="read" || $4=="pip"{print $1}' setup/finders.txt); do say "$f"; get "$f"; done
  exit 0
fi

[ "$(uname)" = Linux ] || { echo "This script installs with apt, and was only tested on Ubuntu 24.04." >&2; exit 1; }
mkdir -p finders build
if [ ! -x env/bin/python ] || [ -e build/env.unfinished ]; then      # the mark stays when a step fails, and then the next run starts this part again
  touch build/env.unfinished; rm -rf env
  say "system packages"
  $SUDO apt-get update -qq
  apt_get build-essential gfortran git patch libgsl-dev libcgal-dev libfftw3-dev libgmp-dev libmpfr-dev
  command -v uv > /dev/null || { python3 -m pip install -q --user --break-system-packages uv; export PATH="$HOME/.local/bin:$PATH"; }
  say "Python packages"
  uv venv -q --python 3.12 env
  pip_ -r setup/requirements.txt
  rm build/env.unfinished
fi

if [ "${1:-}" = versus ]; then
  say "VERSUS (MPI, pmesh, pyrecon)"
  apt_get libopenmpi-dev openmpi-bin libtool automake autoconf
  get VERSUS
  [ -d build/VERSUS ] || cp -r finders/VERSUS build/VERSUS
  pip_ "pyrecon @ git+https://github.com/cosmodesi/pyrecon.git@c9b60a631fec39828da2cbed2ce2de5e98eb10ac"
  pip_ ./build/VERSUS
  exit 0
fi

if [ ! -x build/Revolver/bin/jozov-grid ]; then
  say "REVOLVER, with two small fixes (setup/revolver.patch)"
  get Revolver; rm -rf build/Revolver; cp -r finders/Revolver build/Revolver
  ( cd build/Revolver; patch -s -p1 < "$ROOT/setup/revolver.patch"; PATH="$ROOT/env/bin:$PATH" make > make.log 2>&1 || { tail -20 make.log; exit 1; } )
fi
if [ ! -x build/dive/DIVE ]; then
  say "DIVE"
  get DIVE; mkdir -p build/dive
  g++ -O3 -march=native -DCGAL_HEADER_ONLY=1 finders/DIVE/DIVE.cpp -o build/dive/DIVE -lgmp -lmpfr
fi
if [ ! -x build/AVISM/avism.x ]; then
  say "AVISM"
  get AVISM; rm -rf build/AVISM; cp -r finders/AVISM build/AVISM
  ( cd build/AVISM; mkdir -p bin; make COMP=1 PERIODIC=1 > make.log 2>&1 || { tail -20 make.log; exit 1; } )
fi
if ! env/bin/python -c "import vast.voidfinder" 2> /dev/null; then
  say "VAST"
  get VAST; rm -rf build/VAST; cp -r finders/VAST build/VAST
  pip_ ./build/VAST
fi
say "done. Check it with: env/bin/python benchmark/check.py"
