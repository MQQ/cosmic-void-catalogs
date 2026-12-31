export PATH=/data/voids/env/bin:$PATH PYTHONWARNINGS=ignore RULER=r00 SURVEYS=/ram/surveys WHOLE=/ram/whole GALAXIES=/data/mocks/galaxies HALOS=/ram/halos
nt() { export NT=$1 NUMBA_NUM_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1; }
cd /data/v12/finder
# one step of a chain: its printed results in $O/<name>.txt. Done once is done
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; return 1; fi; }
