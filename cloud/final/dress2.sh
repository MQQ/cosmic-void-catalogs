# The steps of the last day that dress.sh leaves out, with the same survey in the place of the real one: the chance, the two sides of the Galaxy, and lensing and cooling in flat maps
. /data/work/env.sh; nt 4; I=50; D=/ram/dress$I; F=$D/flat64; O=/data/work/logs/dress$I; unset FLAT
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; fi; }
until grep -q "all done" /data/work/logs/dress50.log; do sleep 20; done
for k in large small vide; do ln -sfn /data/chance_$k.pkl $D/chance_$k.pkl; [ -e /data/flat64/chance_$k.pkl ] && ln -sfn /data/flat64/chance_$k.pkl $F/chance_$k.pkl; done
step give truth.py give real $D
export FLAT=64; mkdir -p $F/cross; for f in /data/flat64/cross/*.npz; do [ -e $F/cross/$(basename $f) ] || ln -sfn $f $F/cross/$(basename $f); done
step give_flat truth.py give real $F
export CAP=NGC; step growth_north growth.py real $F; export CAP=SGC ONLY=BGS20,BGS,BOSS1,BOSS2,LRG1,LRG2,LRG+ELG; step growth_south growth.py real $F; unset CAP ONLY
step kappa_flat cross.py real kappa $F
step isw_flat cross.py real isw $F
echo "$(date -u +%H:%M) all of it done"
