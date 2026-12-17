"""Linear probes on frozen features: is the double-descent peak in the representation or in the classifier head?

For a checkpoint we extract the global-average-pooled features of every stage and fit a multinomial logistic
regression on the *probe* split (5k clean images the network never saw). The L2 strength is chosen on a
4k / 1k split of the probe set, then the probe is refit on all 5k. Reported on the test set:
  head_err          the network's own classifier (trained on noisy labels)
  probe_err[s]      linear probe on stage s (s = last: same features the head sees)
  probe_seen_err    probe on the last stage fitted on 5k *clean training* images the network has seen
                    (contrast: are features of memorised-on samples different from fresh ones?)
"""
import torch
import torch.nn.functional as F

from .data import make_data
from .models import make_model

LAMBDAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


@torch.no_grad()
def extract(model, x, bs=1000):
    model.eval()
    outs = None
    for i in range(0, len(x), bs):
        fs = model.features(x[i:i + bs].contiguous(memory_format=torch.channels_last))
        outs = [[] for _ in fs] if outs is None else outs
        for o, f in zip(outs, fs):
            o.append(f.float())
    return [torch.cat(o) for o in outs]


def fit_logreg(x, y, lam, tol=1e-6):
    """Multinomial logistic regression with L2 on the weights, solved to convergence with L-BFGS in float64 on
    the CPU (deterministic; a 100-step GPU float32 solve was not converged and changed test error by ~0.3%)."""
    w = torch.zeros(x.shape[1], 10, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=5000, tolerance_grad=tol, tolerance_change=0,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def probe_error(f_fit, y_fit, f_test, y_test, n_select=1000, seed=0):
    """Choose lambda on a held-out part of the fit set, refit on all of it, return (test error, lambda)."""
    f_fit, f_test = f_fit.double().cpu(), f_test.double().cpu()
    y_fit, y_test = y_fit.cpu(), y_test.cpu()
    mu, sd = f_fit.mean(0), f_fit.std(0) + 1e-6
    z_fit, z_test = (f_fit - mu) / sd, (f_test - mu) / sd
    perm = torch.randperm(len(z_fit), generator=torch.Generator().manual_seed(seed))
    sel, tr = perm[:n_select], perm[n_select:]
    errs = []
    for lam in LAMBDAS:
        w, b = fit_logreg(z_fit[tr], y_fit[tr], lam)
        errs.append(((z_fit[sel] @ w + b).argmax(1) != y_fit[sel]).double().mean().item())
    lam = LAMBDAS[min(range(len(LAMBDAS)), key=errs.__getitem__)]
    w, b = fit_logreg(z_fit, y_fit, lam)
    return ((z_test @ w + b).argmax(1) != y_test).double().mean().item(), lam


def probe_checkpoint(cfg, state, data=None, device="cuda"):
    d = data or make_data(n_train=cfg["n_train"], noise=cfg["noise"], seed=cfg["data_seed"], device=device)
    torch.manual_seed(cfg["seed"])  # state=None: the run's random initialisation (same seed as dd.train)
    model = make_model(cfg["arch"], cfg["k"]).to(device).to(memory_format=torch.channels_last)
    if state is not None:
        model.load_state_dict(state)
    f_probe, f_test = extract(model, d.x_probe), extract(model, d.x_test)
    res = {"head_err": (model.fc(f_test[-1]).argmax(1) != d.y_test).float().mean().item(),
           "probe_err": [], "probe_lambda": []}
    for fp, ft in zip(f_probe, f_test):
        e, lam = probe_error(fp, d.y_probe, ft, d.y_test)
        res["probe_err"].append(e)
        res["probe_lambda"].append(lam)
    # same-size probe on clean training samples the network was trained on
    clean = (~d.is_noisy).nonzero().squeeze(1)[:len(d.x_probe)]
    f_seen = extract(model, d.x_train[clean])[-1]
    res["probe_seen_err"], _ = probe_error(f_seen, d.y_train_clean[clean], f_test[-1], d.y_test)
    return res
