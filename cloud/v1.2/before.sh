# Version 1.2, before the freeze: everything that needs only simulations, and the clustering of the real galaxies. No result of the cosmology from a real survey. Three chains at once
. /data/work/env12.sh; O=/data/work/logs/v12/before; mkdir -p $O /ram/pw; U=/data; F=/data/flat64; unset FLAT
[ -e $O/names.done ] || { for d in /data/catalogs /data/mocks /data/flat64/catalogs /data/flat64/mocks /data/om0.27 /data/om0.37 /data/flat64/om0.27 /data/flat64/om0.37 /data/map-flat /data/map-tall /data/map-near /data/map-wide /data/flat64/map-flat /data/flat64/map-tall /data/flat64/map-near /data/flat64/map-wide /data/new /data/nseries /ram/flat64/mocks; do python /data/work/rename.py $d 48 || exit 1; done > $O/names.txt 2>&1 && touch $O/names.done && echo "$(date -u +%H:%M) ok names" || { echo "FAILED names"; tail -3 $O/names.txt; exit 1; }; }
flat() {
  export FLAT=64; nt ${NT:-4}
  step give_patchy truth.py give patchy $F || return 1
  (unset FLAT; step fields fields.py real 0 /ram/pw $U)      # the clustering of the real galaxies is measured in the usual maps
  step growth_forecast growth.py forecast $F
  step growth_test growth.py test $F
  step bias cosmology.py bias $F
  step others_read others.py read w $F
  step others_miss others.py miss w $F
  step shared /data/work/shared12.py /data/old11/flat64/growth/universes.npz $F/growth/universes.npz
  seq 1 200 | nice -n 5 xargs -P 24 -I{} python -W ignore ap_checks.py sky patchy {} /ram/pw /data > $O/sky_patchy.txt 2> $O/sky_patchy.err; echo "$(date -u +%H:%M) sky patchy: $(ls $F/sky/patchy | wc -l) of 200"
  step ap_expect ap_checks.py expect $F
}
flatcmb() {
  export FLAT=64; nt ${NT:-4}; until [ -e $O/give_patchy.done ]; do sleep 5; done
  step flat_mocks_kappa cross.py mocks kappa $F
  step flat_mocks_isw cross.py mocks isw $F
  step flat_closed_kappa cross.py closed kappa $F
  step flat_closed_isw cross.py closed isw $F
  step flat_desi_kappa cross.py desi kappa $F
}
usual() {
  unset FLAT; nt ${NT:-4}
  step mocks_kappa cross.py mocks kappa $U
  step closed_kappa cross.py closed kappa $U
  step desi_kappa cross.py desi kappa $U
  step mocks_isw cross.py mocks isw $U
  step closed_isw cross.py closed isw $U
  for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step mocks_$v cross.py mocks kappa $U; done; unset LENS
  export LMIN=50; step mocks_l50 cross.py mocks kappa $U; unset LMIN
  export MAP=smica; step mocks_smica cross.py mocks isw $U; unset MAP
  step matter_grid matter_grid.py $U
}
for c in ${*:-flat flatcmb usual}; do $c & done; wait; echo "$(date -u +%H:%M) all done"
