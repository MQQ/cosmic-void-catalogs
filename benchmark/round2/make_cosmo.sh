#!/bin/bash
# Universes with another matter density, for ap_cosmology.py: make_cosmo.sh <first seed> <last seed>. The runs of 27 December 2026 used 101 to 108.
# They keep the random phases of make.sh and sigma8 today. Each takes about 70 seconds on 4 cores and 4 GB of memory.
#   H, L  matter density 0.36 and 0.26 instead of 0.3111, the same Hubble constant
#   P, M  the same two densities, but the physical densities kept, as the CMB fixes them
# g1 has the galaxy density of make.sh in the universe's own coordinates, h1 (P and M only) in the map that assumes 0.3111.
set -e
cd "$(dirname "$0")"; HERE=$PWD; B=$HERE/..; W=${VOIDS_WORK:-$B/../data/round2}; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
[ -x $B/pm ] && [ -x $B/gal ] || $B/runsims.sh compile
mkdir -p "$W/u"; cd "$W/u"
draw() { nice -n 15 $B/gal $1 512 1024 $2 0.5 0.2 1.0 1 1 0 1.5; }
for spec in "H 0.36 0.6766 0.0490" "L 0.26 0.6766 0.0490" "P 0.36 0.6290 0.05670 3.841862e-4" "M 0.26 0.7401 0.04095 3.349393e-4"; do
  read t om h ob n <<< "$spec"
  for s in $(seq $1 $2); do
    p=$t$s; [ -f ${p}_g1.f32 ] && [ ! -f ${p}_x.f32 ] && continue
    OM=$om HH=$h OB=$ob nice -n 15 $B/pm 512 1024 $s 0.6667 20 $p
    if [ -n "$n" ]; then draw $p $n; mv ${p}_g1.f32 ${p}_h1.f32; fi
    draw $p 3.6e-4
    $B/../env/bin/python $HERE/reduce.py $p
    rm -f ${p}_x.f32 ${p}_u.f32 ${p}_rho.f32
    echo "$(date +%T) $p done"
  done
done
