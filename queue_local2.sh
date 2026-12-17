#!/usr/bin/env bash
# Local run queue v2 (Dec 15, replaces queue_local.sh): one seed of every experiment first, then more seeds.
# Finished runs are skipped, so the queue can be killed and restarted at any time.
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=python
K=2,4,6,8,10,12,14,16,20,24,32,48,64
KF=6,10,16,24,64            # fairness control: a few widths around / after the peak
COMMON="--epochs 400"

# let a sweep that is already running finish first (pass its pid)
if [ $# -gt 0 ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi

for seed in 0 1 2; do
  $PY run.py --exp E2_noise --k $K --noise 0,0.1 --seeds $seed $COMMON
  [ $seed -gt 0 ] && $PY run.py --exp E0 --k $K --noise 0.2 --seeds $seed $COMMON
  $PY run.py --exp E5_fair --k $KF --noise 0.2 --add_probe --seeds $seed $COMMON
  $PY run.py --exp E4_size --k $K --noise 0.2 --n_train 10000,20000 --seeds $seed $COMMON
  $PY run_probes.py E0; $PY run_probes.py E2_noise; $PY run_probes.py E4_size
done
echo "queue finished $(date)"
