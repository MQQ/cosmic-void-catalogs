# r00 in phase 0 seven more times with other random numbers (d01 to d07 of recipes.py): twins with less noise for the universes that are not the assumed one
. /data/work/env.sh; export NT=8 NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 HALOS=/ram/halos SURVEYS=/ram/surveys; unset KEEP; cd /data/voids/finder; L=/data/work/logs/draws; mkdir -p $L
one() { ONLY=$1 nice -n 2 /data/voids/abacus/bin/python -W ignore recipes.py make d01-d07 0 /data > $L/$2.log 2>&1 && echo "$(date -u +%H:%M) ok $1" || echo "$(date -u +%H:%M) FAILED $1"; }
one BOSS boss & one BGS bgs & one BGS20 bgs20 & one LRG,ELG lrg & wait
for d in 1 2 3 4 5 6 7; do for v in 0 1 2 3; do echo "FLAT=64 python job.py d0$d $v /ram/pw /data novide"; done; done > /ram/todoD.txt
ls /ram/surveys/d0?/*_*.npz | grep -vc ph000
(setsid nohup nice -n 2 bash /data/work/pool.sh 28 4 /data/work/todoD.txt > /data/work/logs/poolD.out 2>&1 < /dev/null &); sleep 2; cat /ram/todoD.txt >> /data/work/todoD.txt
echo "$(date -u +%H:%M) searches started"
