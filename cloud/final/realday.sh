# The real surveys with the final method, once: after the test set (docs/final-method.md). Then the checks that have a rule, and those without one. Lensing and cooling in the usual maps (U), growth and geometry in flat ones (F)
. /data/work/env.sh; nt 4; export GALAXIES=/ram/galaxies; U=/data; F=/data/flat64; O=/data/work/logs/realday; mkdir -p $O /ram/realwork; unset FLAT
[ -s /data/work/frozen.sha ] && sha256sum -c --quiet /data/work/frozen.sha || { echo "not frozen, or a program differs"; exit 1; }
[ -e /data/work/logs/testday/judge_ns.done ] || { echo "the test set comes first"; exit 1; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; fi; }
step give truth.py give real $U
step kappa cross.py real kappa $U
step isw cross.py real isw $U
step galaxies cross.py galaxies /ram/realwork $U
step parts parts.py make /ram/realwork $U
step show parts.py show $U
export FLAT=64
step give_flat truth.py give real $F
step growth growth.py real $F
step results cosmology.py results $F
export CAP=NGC; step growth_north growth.py real $F; export CAP=SGC ONLY=BGS20,BGS,BOSS1,BOSS2,LRG1,LRG2,LRG+ELG; step growth_south growth.py real $F; unset CAP ONLY
step choices cosmology.py choices $F
step checks ap_checks.py real $F
step kappa_flat cross.py real kappa $F
step isw_flat cross.py real isw $F
unset FLAT
step profile cross.py profile kappa $U
for s in 45 30 37 52 60; do export SMOOTH=$s; step super$s supervoids.py test $U; done; unset SMOOTH
step together supervoids.py together $U
for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step real_$v cross.py real kappa $U; done; unset LENS
step versions cross.py versions $U
export LMIN=50; step real_l50 cross.py real kappa $U; unset LMIN
export MAP=smica; step real_smica cross.py real isw $U; unset MAP
echo "$(date -u +%H:%M) all done"
