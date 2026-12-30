# Everything before the freeze that needs only simulations, in flat maps, as soon as its input is there. Printed results in /data/work/logs/final
. /data/work/env.sh; nt 12; export FLAT=64; F=/data/flat64; O=/data/work/logs/final; mkdir -p $O; R=$(seq -s, -f 'r%02g' 0 14)
wait_for() { until [ "$(python3 /data/work/left.py "$1" | cut -d' ' -f1)" = 0 ]; do sleep 30; done; echo "$(date -u +%H:%M) there: $1"; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -3 $O/$n.err; exit 1; fi; }
wait_for '^FLAT=64 python job.py r[01][0-9] [0-9]+ .*/data novide'
step own truth.py own $R $F
step mark truth.py mark 0-9 $F
step learn truth.py learn 0-5 6-9 $F
step recipes truth.py recipes $F
wait_for '^FLAT=64 (WHOLE=/ram/whole )?python job.py (whole|abacus) '
step give truth.py give $R,abacus,whole,ez,patchy $F
wait_for 'ap_checks.py map (flat|tall|near|wide) r00|job.py r00-(slow|fast|weak|hot) '
nt 2
step growth_forecast growth.py forecast $F
step growth_test growth.py test $F
step bias cosmology.py bias $F
nt 4
step cross_prepare cross.py prepare $F
step cross_mocks_kappa cross.py mocks kappa $F
step cross_closed_kappa cross.py closed kappa $F
step cross_recipes_kappa cross.py recipes kappa $F
step cross_desi_kappa cross.py desi kappa $F
step cross_mocks_isw cross.py mocks isw $F
step cross_closed_isw cross.py closed isw $F
echo "$(date -u +%H:%M) all done"
