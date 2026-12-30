# Version 1.1 of the catalogs, the simulated surveys: what does not depend on the test set or the real surveys. Into /ram/v1.1 (a link from /data/v1.1), later to our storage
. /data/work/env.sh; nt 1; unset FLAT RULER ANSWERS; cd /data/voids/finder; rm -rf /ram/v1.1/*; L=/data/work/logs/rel11; mkdir -p $L; N=8
nice -n 5 python -W ignore truth.py give noise /data
go() { local s=$SECONDS; nice -n 12 python -W ignore release.py mocks $1 $2 $3 /data $N > $L/${FLAT:+flat_}$1.txt 2>&1 && echo "$(date -u +%H:%M) ok ${FLAT:+flat }$1 $((SECONDS - s)) s" || echo "$(date -u +%H:%M) FAILED ${FLAT:+flat }$1"; }
go r00 0 93; go abacus 0 24; go noise 1 10; go whole 0 324; for r in $(seq -f 'r%02g' 1 14); do go $r 0 53; done; go patchy 1 500; go ez 1 400
export FLAT=64
go r00 0 93; go abacus 0 24; go whole 0 324; for r in $(seq -f 'r%02g' 1 14); do go $r 0 53; done
echo "$(date -u +%H:%M) all done"
