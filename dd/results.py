"""Load runs and compute the quantities used in the report."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(exp, **filters):
    """All runs of an experiment as a list of dicts (json content + path), filtered by config values."""
    runs = []
    for f in sorted(Path("runs", exp).glob("*.json")):
        r = json.loads(f.read_text())
        if all(r["config"].get(k) == v for k, v in filters.items()):
            r["path"] = f
            pf = f.parent / "probe" / f.name
            r["probe"] = json.loads(pf.read_text()) if pf.exists() else {}
            runs.append(r)
    return runs


def group(runs, key="k"):
    g = defaultdict(list)
    for r in runs:
        g[r["config"][key]].append(r)
    return dict(sorted(g.items()))


def probs(run, which="final"):
    z = np.load(run["path"].with_name(run["path"].name[:-5] + ".npz"))
    return z[which].astype(np.float32), z["y_test"].astype(np.int64)


def bias_variance(runs, which="final"):
    """Squared-loss bias/variance decomposition of the softmax outputs over seeds (Yang et al. 2020),
    plus 0-1 error of the individual models and of their probability-averaged ensemble."""
    P = []
    for r in runs:
        p, y = probs(r, which)
        P.append(p)
    P = np.stack(P)                                    # seeds, N, C
    onehot = np.eye(P.shape[-1], dtype=np.float32)[y]
    mean = P.mean(0)
    bias2 = ((mean - onehot) ** 2).sum(-1).mean()
    var = ((P - mean) ** 2).sum(-1).mean()             # biased (1/S) estimate, as in Yang et al.
    err_single = np.mean([(p.argmax(1) != y).mean() for p in P])
    err_ens = (mean.argmax(1) != y).mean()
    return {"bias2": float(bias2), "variance": float(var), "mse": float(bias2 + var),
            "err_single": float(err_single), "err_ensemble": float(err_ens), "n_seeds": len(P)}


def summary(runs, metric):
    """mean, std over seeds of a scalar metric given as a function of a run."""
    v = np.array([metric(r) for r in runs], dtype=float)
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
