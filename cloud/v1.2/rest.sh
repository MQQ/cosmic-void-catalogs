# Version 1.2: the statistics of the real lists again, and the finished files. SDSS's lists are new in both sets, BOSS's northern ones in the flat set, and so are the northern lists of BOSS's fast mocks. None of this reads a result of the cosmology
#   rest.sh stats      numbers, sizes, profiles, pairs of surveys, the 2017 catalog. Needs the working lists of the usual maps
#   rest.sh after      what compares our own mocks with the errors of the reading, so it comes after reading.sh
#   rest.sh lists      the finished files, in /data/v1.2 (a link into the machine's memory: the disk has no room). Needs the flat lists of the fast mocks, too
. /data/work/env12.sh; nt ${NT:-6}; U=/data; F=/data/flat64; O=/data/work/logs/v12/rest; mkdir -p $O /ram/pw; unset FLAT AGAINST
give() { step give truth.py give real $U; (export FLAT=64; step give_flat truth.py give real $F); }
stats() {
  step census census.py real 0 /ram/pw $U; step pairs_close pairs.py real close /ram/pw $U; step inside inside.py real $U; step catalog_2017 catalog_2017.py $U
  step pairs pairs.py show $U; step pairs_where pairs.py where $U; step pairs_chance pairs_chance.py show $U $U/pairs_chance.npz; step cluster cluster.py $U; step compare compare.py $U; step extremes extremes.py $U; step fields_show fields.py show $U; step slab figures.py slab $U
  step results results.py $U; export AGAINST=r00; step results_r00 results.py $U; unset AGAINST; step two_sets test_robust.py sets real 0 1 $U; }
after() { step test_errors test_errors.py $U; }
lists() {
  step rel_real release.py real $U
  export FLAT=64; step relf_real release.py real $U; step relf_patchy release.py mocks patchy 1 2048 $U 40; step relf_changed release.py changed $U 24; step early early.py real $U $U/v1.2 flat; unset FLAT; step early_usual early.py real $U $U/v1.2
  step numbers catalog_numbers.py $U/v1.2/real $U/v1.2/flat/real; }
give && for s in "$@"; do $s; done; echo "$(date -u +%H:%M) all done: $*"
