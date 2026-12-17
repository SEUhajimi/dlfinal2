# Where does the double-descent peak live?

NYU Deep Learning, Fall 2026, Project 3. The report source is in `report/` (`report.tex`, AAAI two-column format).

A ResNet18 trained on CIFAR-10 with noisy labels shows model-wise double descent: its test error peaks at the width
where it can just fit the noisy training set. We wanted to know whether the extra error at that peak comes from a
worse learned representation or only from the linear classifier on top. To find out, we freeze each trained network
and fit a linear probe on its features, using 5k clean images the network has never seen.

The probe curve has no peak. Almost all of the extra error is added by the last layer, and how much it adds follows
the fraction of noisy labels the network has memorised. The same holds for epoch-wise double descent, and without
label noise the network and the probe agree.

## Setup
We used Python 3.14 and PyTorch 2.14 with CUDA 13 on an RTX 5070 laptop GPU (Windows 11). Python 3.10+ and
PyTorch 2.4+ should also work.
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # use the CUDA build for your driver
pip install -r requirements.txt
```
CIFAR-10 is downloaded to `data/` the first time it is needed.

## Reproducing the results
`./run_all.sh` runs every experiment in the report, then the probes and the figures. Each `run.py` call trains all
combinations of the comma-separated values, one model at a time, and skips runs that already exist, so it is safe to
stop and restart. The individual steps are:

| command | what it does | time on an RTX 5070 laptop |
|---|---|---|
| `python run.py --exp E0 --k 2,4,6,8,10,12,14,16,20,24,32,48,64 --noise 0.2 --seeds 0,1,2 --epochs 400` | baseline, 20% label noise | about 3 h per seed |
| `python run.py --exp E2_noise --k <same> --noise 0,0.1 --seeds 0,1,2 --epochs 400` | label-noise experiment | about 6 h per seed |
| `python run.py --exp E4_size --k <same> --noise 0.2 --n_train 10000,20000 --seeds 0,1,2 --epochs 400` | training-set size | about 2 h per seed |
| `python run.py --exp E5_fair --k 6,10,16,24,64 --noise 0.2 --add_probe --seeds 0,1,2 --epochs 400` | network also trained on the 5k probe images | about 1.3 h per seed |
| `python run_probes.py E0` (likewise `E2_noise`, `E4_size`) | linear probes on every saved checkpoint | about 10 s per checkpoint |
| `python report_figures.py` | figures in `report/figures/`, tables and numbers in `report/tables/` | under a minute |
| `python make_figures.py E0` | extra per-experiment plots in `figures/` | under a minute |

`runs/pilot` is a single-seed pilot (45k/5k split, no checkpoints) that we used to pick the number of epochs and
the widths.

## Data split
For each seed, the 50k CIFAR-10 training images are split into 40k training images, in which a fraction *p* of the
labels is replaced by a random wrong class, a clean validation set of 5k used only for early stopping, and a clean
probe set of 5k that the network never sees and that is used only to fit probes. Every reported number is on the
official 10k test set. The seed controls the initialisation, batch order, data split and which labels are
corrupted, and figures show the mean and one standard deviation over 3 seeds.

## Model, training and probes
- PreActResNet18 with stage widths k, 2k, 4k, 8k, as in Nakkiran et al. (2020). k = 64 is the standard ResNet18
  with 11.2M parameters.
- Adam with a constant learning rate of 1e-4, batch size 128, random crops and flips, no weight decay, 400 epochs,
  bf16 autocast. Each training step runs as a CUDA graph, which makes small widths about 2.6× faster.
- The probe is a multinomial logistic regression on the global-average-pooled, standardised features of each stage.
  The L2 strength is chosen on a 4k/1k split of the probe set, the probe is refitted on all 5k images, and it is
  solved to convergence in float64 with L-BFGS.

## Code
- `dd/data.py`: loads CIFAR-10 onto the GPU, builds the train/val/probe/test split, adds label noise, and does
  augmentation on the GPU.
- `dd/models.py`: the width-k PreActResNet18 with per-stage features (plus a small CNN that the report does not use).
- `dd/train.py`: training loop, memorisation logging and checkpoints.
- `dd/probe.py`: linear probes. `dd/results.py`: loading runs, bias/variance decomposition and ensemble error.
- `run.py` and `run_probes.py` run the experiments; `report_figures.py` and `make_figures.py` make figures and tables.
- `bench.py` and `bench_graph.py` measure training speed; we used them to plan the compute budget.

## Results
Each run writes `runs/<exp>/<run>.json`, containing the config, learning curves at 40 log-spaced epochs, final and
early-stopped metrics, and run time. Next to it, `runs/<exp>/<run>.npz` holds the test-set softmax at the end of
training and at the best validation epoch, and `runs/<exp>/probe/<run>.json` holds the probe results for each
checkpoint. Model weights (`runs/<exp>/ckpt/`, about 15 GB) are not in the repository.

## Acknowledgements
The setup follows Nakkiran et al. (2020), *Deep Double Descent*. No external double-descent code was used.
