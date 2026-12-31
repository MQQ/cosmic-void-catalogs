#!/bin/bash
# Installs the project's Python environment and the public finders on a Mac with Apple silicon. No container needed.
#   setup/install-mac.sh     env/ with the Python packages, exodus, pyVIDE and BitVF, then REVOLVER and VIDE 2.0
# Needs mamba or conda. Takes about 10 minutes and builds with one core. Our own finder needs only env/.
# Finders are fetched at the versions in setup/finders.txt. AVISM, DIVE, VAST and VERSUS have not been tried on a Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD; E=$ROOT/env
say() { echo "== $*"; }
get() {   # clone finders/<name> at the tested version
  [ -d "finders/$1/.git" ] && return 0
  local url sha
  read -r url sha < <(awk -v n="$1" '$1==n{print $2,$3}' setup/finders.txt)
  git init -q "finders/$1"
  git -C "finders/$1" fetch -q --depth 1 "$url" "$sha"
  git -C "finders/$1" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "This script is for a Mac with Apple silicon. On Ubuntu use setup/install-ubuntu.sh" >&2; exit 1; }
mkdir -p finders build

if [ ! -x env/bin/python ] || [ -e build/env.unfinished ]; then      # the mark stays when a step fails, and then the next run starts this part again
  touch build/env.unfinished
  say "Python packages and compilers"
  "$(command -v mamba || command -v conda)" create -y -q -p "$E" -c conda-forge --override-channels \
    python=3.12 numpy=1.26.4 scipy=1.12.0 numba scikit-learn astropy healpy matplotlib h5py psutil cython=3.0 pyfftw \
    setuptools=79 wheel pip c-compiler cxx-compiler fortran-compiler "fftw=3.3.10=nompi*" gsl cgal-cpp gmp mpfr \
    llvm-openmp make cmake pkg-config > build/env.log 2>&1 || { tail -20 build/env.log; exit 1; }
  env/bin/python -m pip install -q --no-deps --force-reinstall healpy==1.19.0        # the conda build wants NumPy 2
  env/bin/python -m pip install -q --no-deps pyvide==1.0.0 pysif==0.6.1 bitvf==0.2.0 otswap==0.5.0 multivoro==0.1.3
  # some wheels bring their own copy of the OpenMP library, and two copies in one program crash: make them all use env/'s
  find env/lib/python3.12/site-packages -name libomp.dylib -type f | while read -r f; do mv "$f" "$f.orig"; ln -s "$E/lib/libomp.dylib" "$f"; done
  rm build/env.unfinished
fi

get Revolver; get vide_public
if [ ! -x build/Revolver/bin/jozov-grid ]; then
  say "REVOLVER, with two small fixes (setup/revolver.patch)"
  rm -rf build/Revolver; cp -r finders/Revolver build/Revolver
  ( cd build/Revolver; patch -s -p1 < "$ROOT/setup/revolver.patch"
    PATH="$E/bin:$PATH" make CC="$E/bin/clang -Wno-implicit-function-declaration -Wno-implicit-int -Wno-int-conversion" > make.log 2>&1 || { tail -20 make.log; exit 1; } )
fi

if [ ! -x env/bin/vide ]; then
  say "VIDE 2.0 (about 3 minutes; its build only works one step at a time)"
  rm -rf build/vide; cp -r finders/vide_public build/vide
  ( cd build/vide; export PATH="$E/bin:$PATH" CONDA_PREFIX="$E" CC="$E/bin/clang" CXX="$E/bin/clang++" CMAKE_PREFIX_PATH="$E" CMAKE_BUILD_PARALLEL_LEVEL=1
    export CPATH="$E/include/healpix_cxx:$E/include" LIBRARY_PATH="$E/lib" LDFLAGS="-L$E/lib -lomp -Wl,-rpath,$E/lib"
    "$E/bin/python" -m pip install --no-deps -v . > build.log 2>&1 || { tail -20 build.log; exit 1; } )
fi
say "done"
