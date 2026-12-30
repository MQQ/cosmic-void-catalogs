# The last tests before the freeze (simulations of the learning pile only): the known universes against 24 draws of their twins; then, with all fast mocks, everything that uses them. Printed results in /data/work/logs/final4
. /data/work/env.sh; nt 8; export FLAT=64; F=/data/flat64; O=/data/work/logs/final4; mkdir -p $O
wait_for() { until [ "$(python3 /data/work/left.py "$1" | cut -d' ' -f1)" = 0 ]; do sleep 20; done; echo "$(date -u +%H:%M) there: $1"; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; fi; }
wait_for 'job.py d[0-9]+'
step read24 others.py read w $F
step miss24 others.py miss w $F
step judge24 others.py judge w $F
wait_for '^FLAT=64 python job.py (ez|patchy)'
W=$(cd $F/mocks; ls -d w[0-9]* d[0-9]* | tr '\n' ','); step give truth.py give ez,patchy,$W"r00" $F
step growth_forecast growth.py forecast $F
step growth_test growth.py test $F
step bias cosmology.py bias $F
step others_read others.py read w $F
step others_miss others.py miss w $F
step others_judge others.py judge w $F
step ap_expect ap_checks.py expect $F
step nseries_forecast nseries.py forecast /data/nseries
export AS=patchy; step play_nsread nseries.py read /data/nseries; step play_nsjudge nseries.py judge /data/nseries; unset AS
echo "$(date -u +%H:%M) all done"
