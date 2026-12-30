#!/bin/bash
# A queue that stays open: pool.sh <how many at once> <threads each> <file>. Runs every line of the file as a command in the folder of the programs, also lines that are added later. kill -USR1 or -USR2 to its xargs: one more, or one less, at once
# One line per command in <file>.log says ok or FAILED, with the end of its log. The logs are in /data/work/logs/pool
export PATH=/data/voids/env/bin:$PATH NT=$2 NUMBA_NUM_THREADS=$2 OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=$2 PYTHONWARNINGS=ignore HALOS=/ram/halos SURVEYS=/ram/surveys GALAXIES=/data/mocks/galaxies BIG=60
cd /data/voids/finder; mkdir -p /data/work/logs/pool; touch "$3"
tail -n +1 -f "$3" | xargs -P "$1" -d '\n' -I{} bash -c 'n=$(echo "{}" | tr -c "a-zA-Z0-9.+-" "_" | cut -c1-90); s=$SECONDS; if ( {} ) > /data/work/logs/pool/$n.log 2>&1; then echo "ok $((SECONDS - s)) s {}"; else echo "FAILED {}"; tail -3 /data/work/logs/pool/$n.log; fi' >> "$3.log" 2>&1
