"""Train one model and record full learning curves.

Output: <out>.json (config, curves, final + early-stopped metrics), <out>.npz (test-set softmax at the
end of training and at the best-validation epoch, float16, for bias/variance analysis across seeds), and
weights in <exp>/ckpt/<name>/ (ep<E>.pt at `n_ckpts` log-spaced epochs incl. the last, best.pt = best val acc)
for the linear-probe analysis.
"""
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import augment, make_data
from .models import make_model, n_params


@dataclass
class Config:
    arch: str = "resnet18"
    k: int = 64
    n_train: int = 40000
    noise: float = 0.15
    seed: int = 0               # model init + batch order
    data_seed: int = 0          # split + which labels are corrupted
    epochs: int = 300
    batch: int = 128
    lr: float = 1e-4            # Adam, constant (Nakkiran et al. 2019)
    wd: float = 0.0
    aug: bool = True
    label_smoothing: float = 0.0
    add_probe: bool = False     # fairness control: also train on the 5k clean probe images
    graph: bool = True          # CUDA-graph the training step (2-3x faster for small widths)
    n_evals: int = 40           # evaluation points, log-spaced over epochs
    n_ckpts: int = 8            # saved checkpoints, log-spaced over epochs (always includes the last)
    extra: dict = field(default_factory=dict)


def eval_points(epochs, n):
    pts = np.unique(np.round(np.geomspace(1, epochs, n)).astype(int))
    return set(pts.tolist()) | {epochs}


@torch.no_grad()
def predict(model, x, bs=2000):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x[i:i + bs].contiguous(memory_format=torch.channels_last)).float())
    model.train()
    return torch.cat(out)


def _stats(logits, y):
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def train(cfg: Config, out: Path, device="cuda", log=print):
    out = Path(out)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    d = make_data(n_train=cfg.n_train, noise=cfg.noise, seed=cfg.data_seed, device=device, add_probe=cfg.add_probe)
    n_train = len(d.x_train)
    model = make_model(cfg.arch, cfg.k).to(device).to(memory_format=torch.channels_last)
    # Adam with constant lr (Nakkiran et al.); weight decay is decoupled (AdamW-style) and optional.
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, capturable=cfg.graph)
    steps_per_epoch = n_train // cfg.batch      # drop the last partial batch: fixed shapes for the graph
    evals = eval_points(cfg.epochs, cfg.n_evals)
    curves = {k: [] for k in ["epoch", "train_loss", "train_acc", "clean_fit", "noisy_fit", "noisy_true",
                              "val_loss", "val_acc", "test_loss", "test_acc"]}
    best = {"val_acc": -1.0}
    ckpt_dir = out.parent / "ckpt" / out.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpts = eval_points(cfg.epochs, cfg.n_ckpts)
    state_cpu = lambda: {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    sx = torch.zeros(cfg.batch, 3, 32, 32, device=device)
    sy = torch.zeros(cfg.batch, dtype=torch.long, device=device)

    def step():
        x = augment(sx) if cfg.aug else sx
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).float(), sy, label_smoothing=cfg.label_smoothing)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        if cfg.wd > 0:
            with torch.no_grad():
                torch._foreach_mul_(list(model.parameters()), 1 - cfg.lr * cfg.wd)
        opt.step()
        return loss

    if cfg.graph:  # capture one full training step (augment + fwd + bwd + Adam) and replay it
        idx0 = torch.randperm(n_train, device=device)[:cfg.batch]
        sx.copy_(d.x_train[idx0]); sy.copy_(d.y_train[idx0])
        model_state = {k: v.clone() for k, v in model.state_dict().items()}
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_loss = step()
        # undo the warm-up updates: restore weights and BN stats, reset Adam state in place
        model.load_state_dict(model_state)
        with torch.no_grad():
            for st in opt.state.values():
                for v in st.values():
                    v.zero_()
        run_step = lambda: (graph.replay(), static_loss)[1]
    else:
        run_step = step

    g = torch.Generator(device=device).manual_seed(cfg.seed)
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        perm = torch.randperm(n_train, device=device, generator=g)
        for s in range(steps_per_epoch):
            idx = perm[s * cfg.batch:(s + 1) * cfg.batch]
            sx.copy_(d.x_train[idx]); sy.copy_(d.y_train[idx])
            loss = run_step()
        if not math.isfinite(loss.item()):
            log(f"  diverged at epoch {ep}")
            break
        if ep in evals:
            lt = predict(model, d.x_train)
            lv, lte = predict(model, d.x_val), predict(model, d.x_test)
            tl, ta = _stats(lt, d.y_train)
            pred = lt.argmax(1)
            nz = d.is_noisy
            clean_fit = (pred[~nz] == d.y_train[~nz]).float().mean().item()
            noisy_fit = (pred[nz] == d.y_train[nz]).float().mean().item() if nz.any() else float("nan")
            noisy_true = (pred[nz] == d.y_train_clean[nz]).float().mean().item() if nz.any() else float("nan")
            vl, va = _stats(lv, d.y_val)
            sl, sa = _stats(lte, d.y_test)
            for key, v in zip(curves, [ep, tl, ta, clean_fit, noisy_fit, noisy_true, vl, va, sl, sa]):
                curves[key].append(v)
            if va > best["val_acc"]:
                best = {"epoch": ep, "val_acc": va, "test_acc": sa, "test_loss": sl}
                best_probs = lte.softmax(1).half().cpu().numpy()
                torch.save(state_cpu(), ckpt_dir / "best.pt")
        if ep in ckpts:
            torch.save(state_cpu(), ckpt_dir / f"ep{ep}.pt")
        if ep in evals:
            log(f"  ep {ep:4d}  train {ta:.3f} (noisy fit {noisy_fit:.3f})  val {va:.3f}  test {sa:.3f}  "
                f"[{time.time() - t0:.0f}s]")
    final_probs = lte.softmax(1).half().cpu().numpy()
    res = {"config": asdict(cfg), "n_params": n_params(model), "seconds": time.time() - t0,
           "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
           "final": {k: v[-1] for k, v in curves.items()}, "best_val": best, "curves": curves}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.parent / (out.name + ".npz"), final=final_probs, best=best_probs,
                        y_test=d.y_test.cpu().numpy().astype(np.int8))
    (out.parent / (out.name + ".json")).write_text(json.dumps(res, indent=1))
    return res
