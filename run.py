"""Run a sweep: every combination of the comma-separated lists, one model at a time; finished runs are skipped.

  python run.py --exp E1 --k 1,2,4,8,16,32,64 --noise 0,0.1,0.2 --seeds 0,1,2 --epochs 500
Results: runs/<exp>/<run name>.{json,npz}; log: runs/<exp>/log.txt
"""
import argparse
import itertools
import time
from pathlib import Path

from dd.train import Config, train

LISTS = {"k": int, "noise": float, "seeds": int, "n_train": int, "wd": float, "label_smoothing": float}

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True)
p.add_argument("--arch", default="resnet18")
p.add_argument("--k", default="64")
p.add_argument("--noise", default="0.15")
p.add_argument("--seeds", default="0")
p.add_argument("--n_train", default="40000")
p.add_argument("--wd", default="0")
p.add_argument("--label_smoothing", default="0")
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--no_aug", action="store_true")
p.add_argument("--no_graph", action="store_true")
p.add_argument("--add_probe", action="store_true", help="fairness control: train on the clean probe set too")
p.add_argument("--n_evals", type=int, default=40)
p.add_argument("--n_ckpts", type=int, default=8)
p.add_argument("--largest_first", action="store_true", help="run large widths first")
a = p.parse_args()

grid = {name: [typ(v) for v in getattr(a, name).split(",")] for name, typ in LISTS.items()}
combos = list(itertools.product(*grid.values()))
combos.sort(key=lambda c: c[0], reverse=a.largest_first)
root = Path("runs") / a.exp
root.mkdir(parents=True, exist_ok=True)
logf = open(root / "log.txt", "a", encoding="utf8")


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    logf.write(line + "\n"); logf.flush()


for k, noise, seed, n, wd, ls in combos:
    name = f"{a.arch}_k{k}_n{n}_noise{noise}_wd{wd}_ls{ls}_aug{int(not a.no_aug)}{'_plusprobe' if a.add_probe else ''}_s{seed}"
    out = root / name
    if (root / (name + ".json")).exists():
        continue
    cfg = Config(arch=a.arch, k=k, n_train=n, noise=noise, seed=seed, data_seed=seed, epochs=a.epochs,
                 lr=a.lr, wd=wd, aug=not a.no_aug, label_smoothing=ls, graph=not a.no_graph, n_evals=a.n_evals, add_probe=a.add_probe,
                 n_ckpts=a.n_ckpts)
    log(f"[{a.exp}] start {name}")
    r = train(cfg, out, log=log)
    log(f"[{a.exp}] done  {name}  test {r['final']['test_acc']:.4f}  best-val test {r['best_val']['test_acc']:.4f}"
        f"  ({r['seconds'] / 60:.1f} min)")
