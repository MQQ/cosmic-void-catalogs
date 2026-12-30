#!/bin/bash
# Make the two simulated universes (S1, S2) and draw galaxies from them. 5 to 9 minutes each on 2 cores,
# 4 GB of memory, 8 GB of disk in all. Same seeds as the original runs.
#   ./runsims.sh         both universes (./runsims.sh 1 makes only the first)
#   ./runsims.sh bias    then two samples with other galaxy biases (H2 = 2.9, Q2 = 1.4), needed by e8.py
#   ./runsims.sh compile only compile pm.c and gal.c
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(( ($(getconf _NPROCESSORS_ONLN) + 1) / 2 ))}   # half the cores at most
E=$PWD/../env; CC=gcc         # on a Mac the compiler and FFTW are in env/, from setup/install-mac.sh
[ -x "$E/bin/clang" ] && CC="$E/bin/clang -I$E/include -L$E/lib -Wl,-rpath,$E/lib"
$CC -O3 -march=native -fopenmp pm.c -o pm -lfftw3f_omp -lfftw3f -lm
$CC -O3 -march=native -fopenmp gal.c -o gal -lm
[ "${1:-}" = compile ] && exit 0
#   pm   cells side(Mpc/h) seed a_end steps name            (a_end 0.6667 is z = 0.5)
#   gal  name cells side density alpha rhoe eps samples first_seed matter_share velocity_scatter
if [ "${1:-}" = bias ]; then
  for p in H2 Q2; do for q in rho x u; do ln -sf S2_$q.f32 ${p}_$q.f32; done; done
  ./gal H2 512 1024 5e-4 0.9 0.5 1.0 1 1 0 1.5
  ./gal Q2 512 1024 5e-4 0.25 0.05 1.0 1 1 0 1.5
  exit 0
fi
for s in ${1:-1 2}; do
  [ -f S${s}_rho.f32 ] || ./pm 512 1024 $s 0.6667 20 S$s
  n=4; [ $s = 1 ] && n=8
  [ -f S${s}_g1.f32 ] || ./gal S$s 512 1024 5e-4 0.5 0.2 1.0 $n 1 0.03 1.5
done
