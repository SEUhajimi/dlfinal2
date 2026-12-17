#!/usr/bin/env bash
# Runs every experiment in the report, one seed at a time, then the linear probes.
# Finished runs are skipped, so the script can be stopped and restarted at any point.
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python; [ -x "$PY" ] || PY=python
K=2,4,6,8,10,12,14,16,20,24,32,48,64
KF=6,10,16,24,64   # widths for the fairness control
COMMON="--epochs 400"

for seed in 0 1 2; do
  $PY run.py --exp E0       --k $K  --noise 0.2                     --seeds $seed $COMMON
  $PY run.py --exp E2_noise --k $K  --noise 0,0.1                   --seeds $seed $COMMON
  $PY run.py --exp E5_fair  --k $KF --noise 0.2 --add_probe         --seeds $seed $COMMON
  $PY run.py --exp E4_size  --k $K  --noise 0.2 --n_train 10000,20000 --seeds $seed $COMMON
done
for exp in E0 E2_noise E4_size; do $PY run_probes.py $exp; done
$PY report_figures.py
