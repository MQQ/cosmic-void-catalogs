#!/bin/bash
# Make universes for the second test: make.sh <first seed> <last seed>. The runs of 26 December 2026 used 101 to 124.
# Each takes about 80 seconds on 4 cores and 4 GB of memory. The big particle files are removed as soon as the samples exist.
# Every universe gets two samples like DESI's red galaxies (g1, g2). Seeds up to 104 also get two like its bright galaxies (b1, b2).
set -e
cd "$(dirname "$0")"; HERE=$PWD; B=$HERE/..; W=${VOIDS_WORK:-$B/../data/round2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
[ -x $B/pm ] && [ -x $B/gal ] || $B/runsims.sh compile
mkdir -p "$W/u"; cd "$W/u"
for s in $(seq $1 $2); do
  [ -f U${s}_d4.npy ] && continue
  nice -n 15 $B/pm 512 1024 $s 0.6667 20 U$s
  nice -n 15 $B/gal U$s 512 1024 3.6e-4 0.5 0.2 1.0 2 1 0 1.5
  if [ $s -le 104 ]; then
    for a in 1 2; do mv U${s}_g$a.f32 U${s}_r$a.f32; done
    nice -n 15 $B/gal U$s 512 1024 3e-3 0.2 0.2 1.0 2 11 0 1.5
    for a in 1 2; do mv U${s}_g1$a.f32 U${s}_b$a.f32; mv U${s}_r$a.f32 U${s}_g$a.f32; done
  fi
  $B/../env/bin/python $HERE/reduce.py U$s
  rm -f U${s}_x.f32 U${s}_u.f32 U${s}_rho.f32
  echo "$(date +%T) U$s done"
done
