# Dress rehearsal: one of our own surveys (observer 0 in phase 5, or $1) plays the real one in every program of the last day. Nothing real is read except the maps of the CMB, in which this survey has no part: its lensing and cooling must be zero
# D: the usual maps, for lensing and cooling. F: the flat ones, for growth and geometry
. /data/work/env.sh; nt 4; export SURVEYS=/ram/surveys WHOLE=/ram/whole GALAXIES=/ram/galaxies; unset FLAT
I=${1:-50}; D=/ram/dress$I; F=$D/flat64; S=/data/flat64; O=/data/work/logs/dress$I; mkdir -p $F $O $D/work
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; fi; }
until grep -q "all done" /data/work/logs/usual.log; do sleep 20; done
[ -d $D/small ] || FLAT=64 python -W ignore -c "import mocks; mocks.small('r00', $I, '$D', '/data')"
four=$(printf '%04d' $I)
for x in mocks map-flat map-tall map-near map-wide skymaps matter raw; do ln -sfn $S/$x $F/$x; done; for x in mocks skymaps matter raw; do ln -sfn /data/$x $D/$x; done
ln -sfn $D/small $F/small
[ -d $F/catalogs ] || cp -r $S/mocks/r00/$four $F/catalogs; [ -d $D/catalogs ] || cp -r /data/mocks/r00/$four $D/catalogs
for o in 0.27 0.37; do mkdir -p $F/om$o; ln -sfn $S/om$o/mocks $F/om$o/mocks; [ -d $F/om$o/catalogs ] || cp -r $S/om$o/mocks/r00/$four $F/om$o/catalogs; done
mkdir -p $F/growth $D/cross $F/cosmology $F/sky/real
for f in /data/cross/*.npz; do ln -sfn $f $D/cross/$(basename $f); done
for f in cosmology/bias.npz growth/universes.npz; do [ -e $S/$f ] && ln -sfn $S/$f $F/$f; done
for x in abacus c000 ez patchy r00 r00-pole whole; do [ -d $S/sky/$x ] && ln -sfn $S/sky/$x $F/sky/$x; done; cp $S/sky/r00/$four.npz $F/sky/real/0000.npz
for s in '' _30 _37 _52 _60; do mkdir -p $D/super$s/real; for x in ez patchy r00; do ln -sfn /data/super$s/$x $D/super$s/$x; done; cp /data/super$s/r00/$four.npz $D/super$s/real/0000.npz; done
step kappa cross.py real kappa $D
step isw cross.py real isw $D
step galaxies cross.py galaxies $D/work $D
step parts parts.py make $D/work $D
step show parts.py show $D
export FLAT=64
step growth growth.py real $F
step results cosmology.py results $F
step choices cosmology.py choices $F
step checks ap_checks.py real $F
unset FLAT
step profile cross.py profile kappa $D
for s in 45 30 37 52 60; do export SMOOTH=$s; step super$s supervoids.py test $D; done; unset SMOOTH
step together supervoids.py together $D
for v in act-curl act-diff_f150_f090 act-cibdeproj-less act-polonly-less act-tonly-less planck-PP-less planck-TT-less; do export LENS=$v; step real_$v cross.py real kappa $D; done; unset LENS
step versions cross.py versions $D
export LMIN=50; step real_l50 cross.py real kappa $D; unset LMIN
export MAP=smica; step real_smica cross.py real isw $D; unset MAP
echo "$(date -u +%H:%M) all done"
