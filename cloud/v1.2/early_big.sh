. /data/work/env12.sh; nt 8; L=/ram/logs/early; mkdir -p $L /ram/pw /ram/surveys /data/flat64/mocks; [ -d /ram/surveys/r00 ] || tar xf /ram/get/r00.tar -C /ram/surveys; ls /ram/surveys; ls /ram/surveys/r00 | wc -l
one() { i=$1; s=$SECONDS; if FLAT=64 python job.py r00-early $i /ram/pw /data novide > $L/$i.log 2>&1; then echo "ok early $i $((SECONDS - s)) s"; else echo "FAILED early $i"; tail -3 $L/$i.log; fi; }
export -f one; export L
echo $* | tr ' ' '\n' | xargs -P 10 -I{} bash -c 'one {}'; echo "all done"
