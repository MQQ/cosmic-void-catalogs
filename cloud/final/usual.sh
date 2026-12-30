# Lensing, cooling and supervoids are read in the maps as the surveys give them (docs/final-method.md). Everything before the freeze that needs only simulations. Printed results in /data/work/logs/usual
. /data/work/env.sh; nt 12; unset FLAT; F=/data; O=/data/work/logs/usual; mkdir -p $O; R=$(seq -s, -f 'r%02g' 1 14)
wait_for() { until [ "$(python3 /data/work/left.py "$1" | cut -d' ' -f1)" = 0 ]; do sleep 30; done; echo "$(date -u +%H:%M) there: $1"; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -3 $O/$n.err; exit 1; fi; }
if [ ! -d /data/cross_28dec ]; then mkdir /data/cross_28dec /data/chance_28dec; cp -p /data/chance_*.pkl /data/chance_28dec/; for f in /data/cross/*.npz; do case $(basename $f) in sky_*|normal_*) ;; *) mv $f /data/cross_28dec/;; esac; done; echo "the results of 28 December are in /data/cross_28dec and /data/chance_28dec"; fi
wait_for '^python job.py r00 [0-9]+ /ram/pw /data$'
step own truth.py own r00 $F
step learn truth.py learn 0-5 6-9 $F
step give truth.py give r00,abacus,ez,patchy $F
wait_for '^WHOLE=/ram/whole python job.py whole '
step give_whole truth.py give whole $F
nt 4
step prepare cross.py prepare $F
step mocks_kappa cross.py mocks kappa $F
step closed_kappa cross.py closed kappa $F
step desi_kappa cross.py desi kappa $F
step mocks_isw cross.py mocks isw $F
step closed_isw cross.py closed isw $F
for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step mocks_$v cross.py mocks kappa $F; done; unset LENS
export LMIN=50; step mocks_l50 cross.py mocks kappa $F; unset LMIN
export MAP=smica; step mocks_smica cross.py mocks isw $F; unset MAP
wait_for '^python job.py r[01][0-9] [0-9]+ .*/data novide'
nt 12; step give_recipes truth.py give $R $F; nt 4
step recipes cross.py recipes kappa $F
echo "$(date -u +%H:%M) all done"
