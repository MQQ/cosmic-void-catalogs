#!/bin/bash
# Universes for the third test: make.sh <seed> ... The runs of 27 December 2026 used 101 to 104.
# Each seed takes about 2 minutes on 8 cores, 4 GB of memory, and leaves 0.25 GB. Every sample has two draws, 1 and 2, that share the matter.
# "gal" takes the galaxy density, then alpha, which sets the bias. Measured: red galaxies 2.0 at z = 0.5 and 2.3 at 0.95, emission-line galaxies 1.2 at 0.95
# and 1.4 at 1.35, quasars 2.1.
set -e
cd "$(dirname "$0")"; HERE=$PWD; B=$HERE/..; W=${VOIDS_ROUND3:-$B/../data/round3}; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
[ -x $B/pm ] && [ -x $B/gal ] || $B/runsims.sh compile
mkdir -p "$W/u"; cd "$W/u"
draw() { nice -n 12 $B/gal $1 512 1024 $2 $3 0.2 1.0 $4 $5 0 1.5 2>/dev/null; }        # universe, density, alpha, how many draws, name of the first
for s in "$@"; do
  for e in 50:0.6667 95:0.5128 135:0.4255; do                                          # redshift x 100 : scale factor
    n=${e%%:*}; p=E${s}z$n; [ -f ${p}_d4.npy ] && continue
    nice -n 15 $B/pm 512 1024 $s ${e##*:} 20 $p > $p.log 2>&1
    $B/../env/bin/python $HERE/../round2/reduce.py $p
    case $n in
      50) draw $p 3.6e-4 0.5 2 11; draw $p 2.2e-4 0.5 2 21; draw $p 1.2e-4 0.5 2 31;;   # red galaxies: as first tested, DR1 average, DR1 sparse
      95) draw $p 1.2e-4 0.68 2 41; draw $p 1.4e-4 0.04 2 51; draw $p 5.0e-5 0.68 2 61  # red, emission-line, eBOSS red
          [ $s = 102 ] && { draw $p 3.6e-4 0.68 1 91; draw $p 3.6e-4 0.04 1 95; };;     # denser ones, to cut surveys from
      135) draw $p 9.1e-5 0.19 2 71; draw $p 2.1e-5 0.65 2 81;;                         # emission-line, quasars
    esac
    rm -f ${p}_x.f32 ${p}_u.f32 ${p}_rho.f32
  done
  echo "$(date +%T) seed $s done"
done
