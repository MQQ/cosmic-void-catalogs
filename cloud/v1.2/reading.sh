# Version 1.2: the real surveys once more with the frozen method, after three faults were repaired (docs/final-method.md, "The correction"). It refuses to run before the freeze and the rehearsal. The test set is not touched
# U: the usual maps, for lensing and cooling. F: the flat ones, for growth and geometry
. /data/work/env12.sh; nt ${NT:-4}; unset FLAT; U=/data; F=/data/flat64; O=/data/work/logs/v12/reading; mkdir -p $O /ram/realwork
[ -s /data/work/frozen-3.sha ] && sha256sum -c --quiet /data/work/frozen-3.sha || { echo "not frozen, or a program differs"; exit 1; }
grep -q "all done" /data/work/logs/v12/play.log || { echo "the rehearsal comes first"; exit 1; }
one() { unset FLAT; step give truth.py give real $U; step kappa cross.py real kappa $U; step isw cross.py real isw $U; step galaxies cross.py galaxies /ram/realwork $U; step parts parts.py make /ram/realwork $U; step show parts.py show $U; }
two() { export FLAT=64; step give_flat truth.py give real $F; step sky ap_checks.py sky real 0 /ram/realwork /data; step growth growth.py real $F
  (export CAP=NGC; step growth_north growth.py real $F); (export CAP=SGC ONLY=BGS20,BGS,BOSS1,BOSS2,LRG1,LRG2,LRG+ELG; step growth_south growth.py real $F)
  step checks ap_checks.py real $F; step kappa_flat cross.py real kappa $F; step isw_flat cross.py real isw $F; }
three() { unset FLAT; until [ -e $O/kappa.done ]; do sleep 5; done
  for s in 45 30 37 52 60; do export SMOOTH=$s; [ -e $O/supermake$s.done ] || step supermake$s supervoids.py make real 0 /ram/realwork $U; step super$s supervoids.py test $U; done; unset SMOOTH; step together supervoids.py together $U; step profile cross.py profile kappa $U
  for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step real_$v cross.py real kappa $U; done; unset LENS; step versions cross.py versions $U
  export LMIN=50; step real_l50 cross.py real kappa $U; unset LMIN; export MAP=smica; step real_smica cross.py real isw $U; unset MAP; }
one & two & three & wait
export FLAT=64; step results cosmology.py results $F; step choices cosmology.py choices $F; unset FLAT
echo "$(date -u +%H:%M) all done"
