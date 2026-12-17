"""CIFAR-10 held entirely on the GPU, with a clean validation split and seeded label noise.

Split (per data seed):
  official train (50k) -> train pool (40k)
                        + val   (5k, clean labels, model selection only: early stopping, hyper-parameters)
                        + probe (5k, clean labels, never seen by the network: fits the linear probes)
  official test (10k)  -> test (clean labels, all reported numbers)
The training set is the first `n_train` samples of a seeded permutation of the pool; a fraction `noise` of
them get a uniformly random *wrong* label. `is_noisy` marks them so we can measure memorisation directly.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torchvision

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
N_VAL = 5000
N_PROBE = 5000


def _load(root, train):
    ds = torchvision.datasets.CIFAR10(root, train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div_(255)  # N,3,32,32
    return (x - MEAN) / STD, torch.tensor(ds.targets, dtype=torch.long)


@dataclass
class Data:
    x_train: torch.Tensor
    y_train: torch.Tensor        # possibly noisy labels used for training
    y_train_clean: torch.Tensor
    is_noisy: torch.Tensor       # bool
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    x_probe: torch.Tensor
    y_probe: torch.Tensor


def make_data(root="data", n_train=40000, noise=0.0, seed=0, device="cuda", add_probe=False) -> Data:
    """add_probe: fairness control -- the 5k clean probe images are appended to the training set (clean labels),
    so the network itself gets the extra clean data that the linear probe uses."""
    x, y = _load(root, True)
    xt, yt = _load(root, False)
    g = np.random.default_rng(10_000 + seed)
    perm = torch.from_numpy(g.permutation(len(x)))
    val_idx, probe_idx, pool = perm[:N_VAL], perm[N_VAL:N_VAL + N_PROBE], perm[N_VAL + N_PROBE:]
    assert n_train <= len(pool)
    tr = pool[:n_train]
    y_clean = y[tr].clone()
    y_noisy = y_clean.clone()
    n_noisy = int(round(noise * n_train))
    noisy_idx = torch.from_numpy(g.choice(n_train, n_noisy, replace=False))
    # uniformly random label among the 9 wrong classes
    shift = torch.from_numpy(g.integers(1, 10, n_noisy))
    y_noisy[noisy_idx] = (y_clean[noisy_idx] + shift) % 10
    is_noisy = torch.zeros(n_train, dtype=torch.bool)
    is_noisy[noisy_idx] = True
    if add_probe:
        tr = torch.cat([tr, probe_idx])
        y_clean = torch.cat([y_clean, y[probe_idx]])
        y_noisy = torch.cat([y_noisy, y[probe_idx]])
        is_noisy = torch.cat([is_noisy, torch.zeros(len(probe_idx), dtype=torch.bool)])
    to = lambda t: t.to(device)
    return Data(to(x[tr]), to(y_noisy), to(y_clean), to(is_noisy),
                to(x[val_idx]), to(y[val_idx]), to(xt), to(yt), to(x[probe_idx]), to(y[probe_idx]))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random crop (pad 4, reflect) + horizontal flip, done on the GPU for a whole batch."""
    n = x.shape[0]
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), device=x.device)
    j = torch.randint(0, 9, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    xr = xp.gather(2, (i[:, None] + ar[None]).view(n, 1, 32, 1).expand(n, 3, 32, 40))
    out = xr.gather(3, (j[:, None] + ar[None]).view(n, 1, 1, 32).expand(n, 3, 32, 32))
    flip = (torch.rand(n, device=x.device) < 0.5).view(n, 1, 1, 1)
    return torch.where(flip, out.flip(3), out)  # sync-free, so it can be captured in a CUDA graph
