# The rest before the freeze: the checks with other maps at the places of the mocks' voids, the known universes, what the checks of the geometry expect, and the N-series mocks (forecast only). After final1.sh
. /data/work/env.sh; nt 4; export FLAT=64; F=/data/flat64; O=/data/work/logs/final; mkdir -p $O
wait_for() { until [ "$(python3 /data/work/left.py "$1" | cut -d' ' -f1)" = 0 ]; do sleep 30; done; echo "$(date -u +%H:%M) there: $1"; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 5 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -3 $O/$n.err; fi; }
until [ -e $O/cross_closed_isw.done ]; do sleep 30; done
for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step mocks_$v cross.py mocks kappa $F; done; unset LENS
export LMIN=50; step mocks_l50 cross.py mocks kappa $F; unset LMIN
export MAP=smica; step mocks_smica cross.py mocks isw $F; unset MAP
wait_for 'job.py w[0-9]'
until grep -q "^ok w014 0" /data/work/logs/more.log; do sleep 30; done; sleep 60; wait_for 'job.py w[0-9]'
step others_read others.py read w $F
step others_truth others.py truth w $F
step others_miss others.py miss w $F
wait_for 'ap_checks.py (pole|sky) '
step ap_expect ap_checks.py expect $F
wait_for 'nseries.py '
step nseries_compare nseries.py compare /data/nseries
step nseries_forecast nseries.py forecast /data/nseries
echo "$(date -u +%H:%M) all done"
