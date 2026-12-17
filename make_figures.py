"""Figures for the report.   python make_figures.py <exp> [<exp> ...]   ->  figures/<exp>_*.png|pdf

For any width sweep: (a) final / best-val test error vs k, (b) train error and noisy-label memorisation vs k,
(c) model x epoch heatmap of test error, (d) bias-variance vs k when there are >= 2 seeds.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dd.results import bias_variance, group, load, summary

OUT = Path("figures")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


def width_axis(a, ks):
    a.set_xscale("log")
    a.set_xticks(ks, [str(k) for k in ks])
    a.minorticks_off()


def err(key):
    return lambda r: 1 - r["final"][key] if key in r["final"] else np.nan


def width_sweep(exp, split_by=("noise", "n_train", "wd", "label_smoothing", "aug")):
    runs = load(exp)
    if not runs:
        return
    # one curve per setting of the non-width, non-seed parameters
    settings = {}
    for r in runs:
        key = tuple((s, r["config"][s]) for s in split_by)
        settings.setdefault(key, []).append(r)
    varying = [s for s in split_by if len({dict(k)[s] for k in settings}) > 1]
    label = lambda key: ", ".join(f"{s}={dict(key)[s]}" for s in varying) or exp

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for key, rs in sorted(settings.items()):
        g = group(rs)
        ks = np.array(list(g))
        for a, metric, ls in [(ax[0], err("test_acc"), "-"),
                              (ax[0], lambda r: 1 - r["best_val"]["test_acc"], ":"),
                              (ax[1], err("train_acc"), "-"),
                              (ax[2], lambda r: r["final"]["noisy_fit"], "-")]:
            m, s = np.array([summary(v, metric) for v in g.values()]).T
            line, = a.plot(ks, m, ls, marker="o", ms=3, label=label(key) if ls == "-" else None)
            a.fill_between(ks, m - s, m + s, alpha=0.2, color=line.get_color())
    ax[0].set(xlabel="width k", ylabel="test error", title="test error (dotted: early-stopped on val)")
    ax[1].set(xlabel="width k", ylabel="train error (noisy labels)", title="train error")
    ax[2].set(xlabel="width k", ylabel="fraction", title="noisy labels memorised")
    all_ks = sorted({r["config"]["k"] for r in runs})
    for a in ax:
        width_axis(a, all_ks)
    ax[0].legend(fontsize=7)
    save(fig, f"{exp}_width")

    # model x epoch heatmap of test error, one panel per setting (first seed)
    n = len(settings)
    fig, axs = plt.subplots(1, n, figsize=(4 * n, 3.2), squeeze=False)
    for a, (key, rs) in zip(axs[0], sorted(settings.items())):
        g = group(rs)
        ks = list(g)
        ep = np.array(g[ks[0]][0]["curves"]["epoch"])
        M = np.full((len(ks), len(ep)), np.nan)
        for i, k in enumerate(ks):
            c = np.mean([np.array(r["curves"]["test_acc"]) for r in g[k] if len(r["curves"]["test_acc"]) == len(ep)], 0)
            M[i] = 1 - c
        im = a.pcolormesh(ep, np.arange(len(ks)), M, shading="nearest", cmap="viridis")
        a.set(xscale="log", xlabel="epoch", ylabel="width k", title=label(key))
        a.set_yticks(range(len(ks)), ks)
        fig.colorbar(im, ax=a, label="test error")
    save(fig, f"{exp}_heatmap")

    # bias-variance
    if any(len(v) > 1 for v in group(runs).values()):
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
        for key, rs in sorted(settings.items()):
            g = {k: v for k, v in group(rs).items() if len(v) > 1}
            if not g:
                continue
            ks = list(g)
            bv = [bias_variance(v) for v in g.values()]
            l, = ax[0].plot(ks, [b["bias2"] for b in bv], "--", marker="o", ms=3)
            ax[0].plot(ks, [b["variance"] for b in bv], "-", marker="s", ms=3, color=l.get_color(), label=label(key))
            ax[1].plot(ks, [b["err_single"] for b in bv], "-", marker="o", ms=3, color=l.get_color(), label=label(key))
            ax[1].plot(ks, [b["err_ensemble"] for b in bv], ":", marker="^", ms=3, color=l.get_color())
        ax[0].set(xlabel="width k", title="bias$^2$ (dashed) and variance (solid)")
        ax[1].set(xlabel="width k", ylabel="test error", title="single model (solid) vs seed ensemble (dotted)")
        for a in ax:
            width_axis(a, sorted({r["config"]["k"] for r in runs}))
        ax[0].legend(fontsize=7)
        save(fig, f"{exp}_biasvar")


def _settings(runs, split_by=("noise", "n_train", "wd", "label_smoothing", "aug")):
    settings = {}
    for r in runs:
        settings.setdefault(tuple((s, r["config"][s]) for s in split_by), []).append(r)
    varying = [s for s in split_by if len({dict(k)[s] for k in settings}) > 1]
    return settings, (lambda key: ", ".join(f"{s}={dict(key)[s]}" for s in varying))


def _final_key(r):
    return f"ep{r['config']['epochs']}"


def probe_figures(exp):
    """Head vs linear probe across widths (the research question), per-stage probes, and epoch-wise view."""
    runs = [r for r in load(exp) if _final_key(r) in r["probe"]]
    if not runs:
        return
    settings, label = _settings(runs)
    all_ks = sorted({r["config"]["k"] for r in runs})
    for key, rs in sorted(settings.items()):
        g = group(rs)
        ks = np.array(list(g))
        tag = f"{exp}" + ("_" + label(key).replace(", ", "_").replace("=", "") if label(key) else "")
        fin = lambda f: (lambda r: f(r["probe"][_final_key(r)]))
        series = [("network head (end of training)", fin(lambda p: p["head_err"]), "-", "C3"),
                  ("linear probe, unseen clean data", fin(lambda p: p["probe_err"][-1]), "-", "C0"),
                  ("linear probe, seen clean train data", fin(lambda p: p["probe_seen_err"]), "--", "C0"),
                  ("network head, early-stopped (val)", lambda r: r["probe"]["best"]["head_err"], ":", "C2")]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        for name, f, ls, c in series:
            m, sd = np.array([summary(v, f) for v in g.values()]).T
            ax[0].plot(ks, m, ls, color=c, marker="o", ms=3, label=name)
            ax[0].fill_between(ks, m - sd, m + sd, color=c, alpha=0.15)
        ax[0].set(xlabel="width k", ylabel="test error", title="head vs. linear probe on frozen features")
        ax[0].legend(fontsize=7)
        m, sd = np.array([summary(v, fin(lambda p: p["head_err"] - p["probe_err"][-1])) for v in g.values()]).T
        ax[1].plot(ks, m, "-", color="C3", marker="o", ms=3, label="head − probe")
        ax[1].fill_between(ks, m - sd, m + sd, color="C3", alpha=0.15)
        ax[1].axhline(0, color="gray", lw=0.5)
        ax[1].set(xlabel="width k", ylabel="test error gap", title="error the head adds on top of the features")
        tw = ax[1].twinx()
        nm, _ = np.array([summary(v, lambda r: r["final"]["noisy_fit"]) for v in g.values()]).T
        tw.plot(ks, nm, ":", color="k", label="noisy labels memorised")
        tw.set_ylabel("noisy labels memorised", fontsize=8)
        tw.set_ylim(0, 1.05)
        for i, c in enumerate(["C4", "C1", "C2", "C0"]):
            m, sd = np.array([summary(v, fin(lambda p, i=i: p["probe_err"][i])) for v in g.values()]).T
            ax[2].plot(ks, m, "-", color=c, marker="o", ms=3, label=f"stage {i + 1}")
        ax[2].set(xlabel="width k", ylabel="probe test error", title="probe on each stage (end of training)")
        ax[2].legend(fontsize=7)
        for a in ax:
            width_axis(a, all_ks)
        save(fig, f"{tag}_probe")

        # epoch-wise: head vs probe at the saved checkpoints, for a few widths
        show = [k for k in ks if any(len([e for e in r["probe"] if e.startswith("ep")]) > 2 for r in g[k])]
        if len(show) > 5:  # a few representative widths: before, at and after the peak
            show = [k for k in (6, 10, 16, 32, 64) if k in show] or show[:5]
        if show:
            fig, axs = plt.subplots(1, len(show), figsize=(2.4 * len(show), 2.6), sharey=True, squeeze=False)
            for a, k in zip(axs[0], show):
                rs_k = [r for r in g[k] if sum(e.startswith("ep") for e in r["probe"]) > 2]
                eps = sorted(int(e[2:]) for e in rs_k[0]["probe"] if e.startswith("ep"))
                for f, c, name in [(lambda p: p["head_err"], "C3", "head"), (lambda p: p["probe_err"][-1], "C0", "probe")]:
                    v = np.array([[f(r["probe"][f"ep{e}"]) for e in eps] for r in rs_k])
                    a.plot(eps, v.mean(0), "-o", color=c, ms=3, label=name)
                    if len(v) > 1:
                        a.fill_between(eps, v.mean(0) - v.std(0, ddof=1), v.mean(0) + v.std(0, ddof=1), color=c, alpha=0.15)
                a.set(xscale="log", xlabel="epoch", title=f"k={k}")
            axs[0][0].set_ylabel("test error")
            axs[0][0].legend(fontsize=7)
            save(fig, f"{tag}_probe_epochs")


if __name__ == "__main__":
    for exp in sys.argv[1:]:
        width_sweep(exp)
        probe_figures(exp)
