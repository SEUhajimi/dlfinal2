#!/usr/bin/env bash
# Local run queue (Dec 15). Order: one seed of every controlled experiment first, then the remaining seeds.
# Finished runs are skipped, so the queue can be killed and restarted at any time.
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=python
K=2,4,6,8,10,12,14,16,20,24,32,48,64
COMMON="--epochs 400"

# wait for the E0 seed-0 sweep that was started by hand
while [ ! -f runs/E0/resnet18_k64_n40000_noise0.2_wd0.0_ls0.0_aug1_s0.json ]; do sleep 60; done

for seed in 0 1 2; do
  $PY run.py --exp E2_noise --k $K --noise 0,0.1 --seeds $seed $COMMON
  [ $seed -gt 0 ] && $PY run.py --exp E0 --k $K --noise 0.2 --seeds $seed $COMMON
  $PY run.py --exp E4_size --k $K --noise 0.2 --n_train 10000,20000 --seeds $seed $COMMON
done
echo "queue finished $(date)"
