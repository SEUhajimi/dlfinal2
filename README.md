# Where does the double-descent peak live?

NYU Deep Learning, Fall 2026 — Project 3. Report: `report/report.pdf` (source `report/report.tex`).

**Question.** A ResNet trained on CIFAR-10 with noisy labels shows *model-wise double descent*: test error peaks at
the width where the network just fits the noisy training set. Is the extra error at the peak caused by a worse
learned **representation**, or only by the **classifier** on top of it? We answer this with linear probes fitted on
the frozen features using clean images the network never saw.

**Answer (short).** The probe curve has no peak: the peak is added by the final layer, and its size follows the
fraction of noisy labels the network memorises. Same for epoch-wise double descent; no gap without label noise.

## Setup
Python ≥ 3.10, PyTorch ≥ 2.4 with CUDA (tested: Python 3.14, torch 2.14 + CUDA 13, RTX 5070 Laptop, Windows 11).
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # pick the CUDA build for your driver
pip install numpy matplotlib
```
CIFAR-10 is downloaded to `data/` on first use (torchvision).

## Reproducing the results
Each command trains every combination of the comma-separated lists, one model at a time. Finished runs are
skipped, so any command can be interrupted and restarted. `queue_local2.sh` runs everything below in order.

| command | experiment | time (RTX 5070 Laptop) |
|---|---|---|
| `python run.py --exp E0 --k 2,4,6,8,10,12,14,16,20,24,32,48,64 --noise 0.2 --seeds 0,1,2 --epochs 400` | baseline: model-wise double descent, 20% noise | ≈ 3 h per seed |
| `python run.py --exp E2_noise --k <same> --noise 0,0.1 --seeds 0,1,2 --epochs 400` | controlled: label noise | ≈ 6 h per seed |
| `python run.py --exp E4_size --k <same> --noise 0.2 --n_train 10000,20000 --seeds 0,1,2 --epochs 400` | controlled: training-set size | ≈ 2 h per seed |
| `python run.py --exp E5_fair --k 6,10,16,24,64 --noise 0.2 --add_probe --seeds 0,1,2 --epochs 400` | fairness control: network also trained on the 5k clean probe images | ≈ 1.3 h per seed |
| `python run_probes.py E0` (and `E2_noise`, `E4_size`) | linear probes on every saved checkpoint | ≈ 10 s per checkpoint |
| `python report_figures.py` | all report figures (`report/figures/`) and tables / numbers (`report/tables/`) | < 1 min |
| `python make_figures.py E0 ...` | quick diagnostic figures per experiment (`figures/`) | < 1 min |

The pilot (`runs/pilot`, 45k/5k split, no checkpoints) was used only to choose the number of epochs and widths.

## Evaluation protocol
Per seed, the 50k CIFAR-10 training images are split into **train 40k** (a fraction *p* of labels replaced by a random
wrong class), **val 5k** (clean; early stopping only) and **probe 5k** (clean; never seen by the network; fits the
linear probes). All reported numbers are on the official **10k test** set. A seed fixes the initialisation, batch
order, data split and which labels are corrupted. Figures show mean ± 1 std over 3 seeds.

## Model, training, probes
- PreActResNet18 with stage widths [k, 2k, 4k, 8k] (k = 64 is the standard ResNet18, 11.2M parameters), as in
  Nakkiran et al. (2020).
- Adam, lr 1e-4 constant, batch 128, random crop + flip, no weight decay, 400 epochs, bf16 autocast. One training
  step is captured in a CUDA graph (2.6× faster for small widths).
- Linear probe: global-average-pooled features of each stage, standardised, multinomial logistic regression with
  L2 chosen on a 4k/1k split of the probe set, refitted on all 5k, solved to convergence in float64 (L-BFGS).

## Code
- `dd/data.py` — CIFAR-10 on the GPU, train/val/probe/test split, label noise, GPU augmentation.
- `dd/models.py` — width-k PreActResNet18 (and a 5-layer CNN, not used in the report), per-stage features.
- `dd/train.py` — training loop, logging of memorisation, checkpoints.
- `dd/probe.py` — linear probes. `dd/results.py` — loading runs, bias/variance and ensemble error.
- `run.py`, `run_probes.py` — runners; `report_figures.py`, `make_figures.py` — figures and tables.
- `bench.py`, `bench_graph.py` — speed measurements used to plan the compute budget.

## Results layout
`runs/<exp>/<run>.json` — config, learning curves (40 log-spaced epochs), final and early-stopped metrics, run time
and GPU. `runs/<exp>/<run>.npz` — test-set softmax (end of training and best-val epoch). `runs/<exp>/probe/<run>.json`
— probe results per checkpoint. Model weights (`runs/<exp>/ckpt/`, ≈ 15 GB) are not in the repository (`.gitignore`).

## Acknowledgements
Set-up follows Nakkiran et al. (2020), *Deep Double Descent*. No external double-descent code was used.
