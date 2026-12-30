# After the real surveys: the statistics with the final chances of being truly empty, and version 1.1 of the catalogs. No result of the cosmology changes here. rel11.sh has written the simulated surveys that need nothing from the test set
. /data/work/env.sh; nt 6; export GALAXIES=/ram/galaxies; F=/data/flat64; O=/data/work/logs/after; mkdir -p $O; unset FLAT RULER ANSWERS AGAINST
[ -e /data/work/logs/realday/results.done ] || { echo "the real surveys come first"; exit 1; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; fi; }
step give_noise truth.py give noise /data
step inside inside.py real /data
step test_errors test_errors.py /data
step catalog_2017 catalog_2017.py /data
[ -e /data/results_28dec.npz ] || cp /data/results.npz /data/results_28dec.npz
step results results.py /data
export AGAINST=r00; step results_r00 results.py /data; unset AGAINST
step sets_real test_robust.py sets real 0 1 /data
step rel_real release.py real /data
step rel_changed release.py changed /data 12
ln -sfn /data/v1.1 /data/new/v1.1; ln -sfn /data/v1.1 /data/nseries/v1.1
step rel_new release.py mocks r00 100 143 /data/new 12
export FLAT=64
U=$(cd $F/mocks; ls -d u[0-9]* | tr '\n' ','); step give_hidden truth.py give $U"r00" $F
for k in large small; do ln -sfn $F/chance_$k.pkl /data/new/flat64/chance_$k.pkl; done; step give_new truth.py give r00 /data/new/flat64
step relf_real release.py real /data
step relf_changed release.py changed /data 12
step relf_new release.py mocks r00 100 143 /data/new 12
for s in $(cd $F/mocks; ls -d w[0-9]* u[0-9]* d[0-9]*); do step relf_$s release.py mocks $s 0 3 /data 4; done
step relf_ns release.py mocks ns 1 84 /data/nseries 12
step relf_patchy release.py mocks patchy 1 2048 /data 16
step relf_ez release.py mocks ez 1 1000 /data 16
step check_flat release.py check /data
unset FLAT; step check release.py check /data
step numbers catalog_numbers.py /data/v1.1/real /data/v1.1/flat/real
echo "$(date -u +%H:%M) all done"
