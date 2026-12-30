# Rehearsal of the day on which the test set is read, with simulations that are not part of it: the known universes instead of the hidden ones, BOSS's fast mocks instead of the N-series, and phases 8 and 9 instead of the new ones. After final2.sh and usual.sh
. /data/work/env.sh; nt 4; F=/data/flat64; O=/data/work/logs/final; unset FLAT
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 5 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; fi; }
until grep -q "all done" /data/work/logs/final2.log; do sleep 30; done; export FLAT=64
step play_judge others.py judge w $F
export AS=patchy; step play_nsread nseries.py read /data/nseries; step play_nsjudge nseries.py judge /data/nseries; unset AS
P=/ram/play/new; rm -rf /ram/play; mkdir -p $P/flat64/mocks/r00 $P/mocks/r00 $P/skymaps
until grep -q "ok closed_isw" /data/work/logs/usual.log; do sleep 30; done
for x in raw small matter; do ln -sfn /data/$x $P/$x; ln -sfn /data/$x $P/flat64/$x; done; for k in large small vide; do ln -sfn /data/chance_$k.pkl $P/chance_$k.pkl; done
for a in 8 9; do for v in 0 1 2 3; do ln -sfn $F/mocks/r00/00$a$v $P/flat64/mocks/r00/01$((a - 8))$v; cp -r /data/mocks/r00/00$a$v $P/mocks/r00/01$((a - 8))$v; [ -e /data/skymaps/c000_0$a$v.npz ] && ln -sfn /data/skymaps/c000_0$a$v.npz $P/skymaps/c000_1$((a - 8))$v.npz; done; done
step play_rule4_flat truth.py fresh $F $P/flat64
unset FLAT; step play_rule4 truth.py fresh /data $P; step play_give truth.py give r00 $P
mkdir -p /ram/play/usual/cross; for x in mocks catalogs raw small matter skymaps; do ln -sfn /data/$x /ram/play/usual/$x; done; for f in /data/cross/*.npz; do ln -sfn $f /ram/play/usual/cross/$(basename $f); done
step play_rule5 cross.py fresh kappa /ram/play/usual $P
echo "$(date -u +%H:%M) all done"
