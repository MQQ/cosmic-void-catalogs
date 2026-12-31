# Version 1.2, a rehearsal of the reading: one of our own mocks (observer 0 in phase 5) plays the real survey in every program. In the flat maps its BOSS has the early region (r00-early). Growth must be 1, the stretch 0, and lensing and cooling 0,
# because the mock has no part in the real maps of the CMB. D: the usual maps. F: the flat ones
. /data/work/env12.sh; nt ${NT:-4}; unset FLAT; I=${1:-50}; D=/ram/dress$I; F=$D/flat64; S=/data/flat64; O=/data/work/logs/v12/play; mkdir -p $F $O $D/work /ram/pw; four=$(printf '%04d' $I)
[ -d $D/small ] || FLAT=64 python -W ignore -c "import mocks; mocks.small('r00', $I, '$D', '/data')" > $O/small.txt 2>&1
for o in 0.27 0.37; do for n in BOSS1 BOSS2; do FLAT=64 python -W ignore ap_checks.py map $o r00-early $I $n /ram/pw /data > $O/map_"$o"_$n.txt 2>&1 & done; done
FLAT=64 python -W ignore ap_checks.py sky r00-early $I /ram/pw /data > $O/sky.txt 2>&1 & wait
for x in mocks map-flat map-tall map-near map-wide skymaps matter raw; do ln -sfn $S/$x $F/$x; done; for x in mocks skymaps matter raw; do ln -sfn /data/$x $D/$x; done; ln -sfn $D/small $F/small
[ -d $F/catalogs ] || { cp -r $S/mocks/r00/$four $F/catalogs; cp $S/mocks/r00-early/$four/BOSS* $F/catalogs/; }; [ -d $D/catalogs ] || cp -r /data/mocks/r00/$four $D/catalogs
for o in 0.27 0.37; do mkdir -p $F/om$o; ln -sfn $S/om$o/mocks $F/om$o/mocks; [ -d $F/om$o/catalogs ] || { cp -r $S/om$o/mocks/r00/$four $F/om$o/catalogs; cp $S/om$o/mocks/r00-early/$four/BOSS* $F/om$o/catalogs/; }; done
mkdir -p $F/growth $D/cross $F/cosmology $F/sky/real $F/cross
for f in /data/cross/*.npz; do case $(basename $f) in real_*|parts*|galaxies*|supervoids*|profile*) ;; *) ln -sfn $f $D/cross/$(basename $f);; esac; done
for f in $S/cross/*.npz; do case $(basename $f) in real_*) ;; *) ln -sfn $f $F/cross/$(basename $f);; esac; done
for f in cosmology/bias.npz growth/universes.npz; do ln -sfn $S/$f $F/$f; done
for x in abacus ez patchy r00 r00-pole whole; do [ -d $S/sky/$x ] && ln -sfn $S/sky/$x $F/sky/$x; done
python - $S/sky/r00/$four.npz $S/sky/r00-early/$four.npz $F/sky/real/0000.npz <<'E'
import sys, numpy as np
a, b = (dict(np.load(f)) for f in sys.argv[1:3]); a.update(b); np.savez(sys.argv[3], **a); print('sky:', len(a), 'arrays,', len(b), 'of them with the early region')
E
for s in '' _30 _37 _52 _60; do mkdir -p $D/super$s/real; for x in ez patchy r00; do ln -sfn /data/super$s/$x $D/super$s/$x; done; cp /data/super$s/r00/$four.npz $D/super$s/real/0000.npz; done
for k in large small vide; do ln -sfn /data/chance_$k.pkl $D/chance_$k.pkl; [ -e $S/chance_$k.pkl ] && ln -sfn $S/chance_$k.pkl $F/chance_$k.pkl; done
one() { unset FLAT; step give truth.py give real $D; step kappa cross.py real kappa $D; step isw cross.py real isw $D; step galaxies cross.py galaxies $D/work $D; step parts parts.py make $D/work $D; step show parts.py show $D; }
two() { export FLAT=64; step give_flat truth.py give real $F; step growth growth.py real $F; (export CAP=NGC; step growth_north growth.py real $F); (export CAP=SGC ONLY=BGS20,BGS,BOSS1,BOSS2,LRG1,LRG2,LRG+ELG; step growth_south growth.py real $F); step checks ap_checks.py real $F; step kappa_flat cross.py real kappa $F; step isw_flat cross.py real isw $F; }
three() { unset FLAT; until [ -e $O/kappa.done ]; do sleep 5; done; for s in 45 30 37 52 60; do export SMOOTH=$s; step super$s supervoids.py test $D; done; unset SMOOTH; step together supervoids.py together $D; step profile cross.py profile kappa $D
  for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step real_$v cross.py real kappa $D; done; unset LENS; step versions cross.py versions $D
  export LMIN=50; step real_l50 cross.py real kappa $D; unset LMIN; export MAP=smica; step real_smica cross.py real isw $D; unset MAP; }
one & two & three & wait
export FLAT=64; step results cosmology.py results $F; step choices cosmology.py choices $F; unset FLAT
echo "$(date -u +%H:%M) all done"
