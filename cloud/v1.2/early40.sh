# Version 1.2, on the small machine: our own mocks of BOSS with the region that was observed first; then the real SDSS and northern BOSS in the maps for a matter density of 0.27 and 0.37
. /data/work/env12.sh; nt 4; L=/data/work/logs/v12; mkdir -p $L /ram/pw
one() { i=$1; s=$SECONDS; if FLAT=64 python job.py r00-early $i /ram/pw /data novide > $L/early_$i.log 2>&1; then echo "ok early $i $((SECONDS - s)) s"; else echo "FAILED early $i"; tail -2 $L/early_$i.log; fi; }
map() { s=$SECONDS; if FLAT=64 python ap_checks.py map $1 real 0 $2 /ram/pw /data > $L/map_$1_$2.log 2>&1; then echo "ok map $1 $2 $((SECONDS - s)) s"; else echo "FAILED map $1 $2"; tail -2 $L/map_$1_$2.log; fi; }
export -f one map; export L
for p in 0 1 2 3 4 5 6 7 8 9; do for v in 0 1 2 3; do echo $((10 * p + v)); done; done | nice -n 5 xargs -P 4 -I{} bash -c 'one {}'
for o in 0.27 0.37; do ONLY=SDSS nice -n 5 python ap_checks.py small $o /data > $L/small_$o.log 2>&1 && echo "ok small $o" || { echo "FAILED small $o"; tail -3 $L/small_$o.log; }; done
for o in 0.27 0.37; do for n in SDSS BOSS1 BOSS2; do echo $o $n; done; done | nice -n 5 xargs -P 4 -L1 bash -c 'map $0 $1'
echo "all done"
