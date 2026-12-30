# sixteen more draws (d08 to d23), once the first seven are made
. /data/work/env.sh; export NT=8 NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 HALOS=/ram/halos SURVEYS=/ram/surveys; unset KEEP; cd /data/voids/finder; L=/data/work/logs/draws; mkdir -p $L
until grep -q "searches started" /data/work/logs/draws.log; do sleep 10; done
one() { ONLY=$1 nice -n 2 /data/voids/abacus/bin/python -W ignore recipes.py make d08-d23 0 /data > $L/$2_2.log 2>&1 && echo "$(date -u +%H:%M) ok $1" || echo "$(date -u +%H:%M) FAILED $1"; }
one BOSS boss & one BGS bgs & one BGS20 bgs20 & one LRG,ELG lrg & wait
for d in $(seq -f %02g 8 23); do for v in 0 1 2 3; do echo "FLAT=64 python job.py d$d $v /ram/pw /data novide"; done; done >> /data/work/todoD.txt
echo "$(date -u +%H:%M) sixteen more in the queue"
