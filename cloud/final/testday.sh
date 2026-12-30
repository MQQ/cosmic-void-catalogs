# The day of the test set (docs/test-set.md). "read" after the freeze: every reading, nothing is compared with the truth of the hidden universes. "open" once the readings are committed
. /data/work/env.sh; nt 4; export FLAT=64; F=/data/flat64; O=/data/work/logs/testday; mkdir -p $O; W=$1
[ -s /data/work/frozen.sha ] || { echo "the method is not frozen"; exit 1; }
sha256sum -c --quiet /data/work/frozen.sha || { echo "a program differs from the frozen one"; exit 1; }
step() { local n=$1; shift; [ -e $O/$n.done ] && return 0; local s=$SECONDS; if nice -n 2 python -W ignore "$@" > $O/$n.txt 2> $O/$n.err; then touch $O/$n.done; echo "$(date -u +%H:%M) ok $n $((SECONDS - s)) s"; else echo "$(date -u +%H:%M) FAILED $n"; tail -4 $O/$n.err; exit 1; fi; }
if [ "$W" = read ]; then
  step read_u others.py read u $F
  step read_ns nseries.py read /data/nseries
  ( cd $F/growth && sha256sum others_u.npz ; cd /data/nseries/flat64/growth && sha256sum nseries.npz ) > $O/readings.sha; cat $O/readings.sha
  unset FLAT; step own_new truth.py own r00 /data/new; step rule4 truth.py fresh /data /data/new
  for k in large small vide; do ln -sfn /data/chance_$k.pkl /data/new/chance_$k.pkl; done; step give_new truth.py give r00 /data/new
  step rule5 cross.py fresh kappa /data /data/new; export FLAT=64
  step own_new_flat truth.py own r00 /data/new/flat64; step rule4_flat truth.py fresh $F /data/new/flat64
  echo "$(date -u +%H:%M) all read"
elif [ "$W" = open ]; then
  [ -e /data/work/readings.committed ] || { echo "the readings are not committed"; exit 1; }
  ( cd $F/growth && grep others_u $O/readings.sha | sha256sum -c --quiet - && cd /data/nseries/flat64/growth && grep nseries.npz $O/readings.sha | sha256sum -c --quiet - ) || { echo "the readings have changed"; exit 1; }
  step open sealed.py open /data
  step truth_u others.py truth u $F
  step judge others.py judge $F
  step judge_ns nseries.py judge /data/nseries
  echo "$(date -u +%H:%M) all judged"
fi