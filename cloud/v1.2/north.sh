# Version 1.2: the northern half of BOSS's fast mocks again, in flat maps whose early region has its own density. The southern half stays as it is
. /data/work/env12.sh; nt 4; export FLAT=64; mkdir -p /ram/pf /ram/logs/north
one() { i=$1; n=$(printf %04d $i); until [ -e /ram/gal/patchy_"$n"_BOSS_NGC.npy ] && [ -e /ram/gal/patchy_"$n"_BOSS_SGC.npy ]; do sleep 5; done; s=$SECONDS; if python job.py patchy $i /ram/pf /data novide > /ram/logs/north/$n.log 2>&1; then echo "ok $i $((SECONDS - s)) s"; else echo "FAILED $i"; tail -2 /ram/logs/north/$n.log; fi; }
export -f one; seq 1 2048 | nice -n 5 xargs -P 48 -I{} bash -c 'one {}' >> /ram/logs/north.log 2>&1; echo "all done" >> /ram/logs/north.log
