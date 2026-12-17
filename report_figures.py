"""Figures and tables used in the report.   python report_figures.py   ->  report/figures/*.pdf, report/tables/*.tex

Every number in the report comes from runs/ through this script (mean ± std over seeds; std uses ddof=1).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dd.results import bias_variance, group, load

FIG, TAB = Path("report/figures"), Path("report/tables")
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlesize": 8.5})
HEAD, PROBE, SEEN, ES = "#c0392b", "#2471a3", "#5dade2", "#229954"
KS_LABEL = [2, 4, 8, 16, 32, 64]


def final(r):
    return r["probe"][f"ep{r['config']['epochs']}"]


def sweep(exp, **f):
    """{k: [runs]} keeping only runs whose final checkpoint has been probed."""
    return {k: v for k, v in group([r for r in load(exp, **f) if f"ep{r['config']['epochs']}" in r["probe"]]).items()}


def stat(g, fn):
    ks = np.array(list(g))
    vals = [np.array([fn(r) for r in v], float) for v in g.values()]
    m = np.array([v.mean() for v in vals])
    s = np.array([v.std(ddof=1) if len(v) > 1 else 0.0 for v in vals])
    return ks, m, s


def line(a, g, fn, color, label=None, ls="-", marker="o", band=True, scale=100):
    ks, m, s = stat(g, fn)
    a.plot(ks, m * scale, ls, color=color, marker=marker, ms=2.5, lw=1.2, label=label)
    if band:
        a.fill_between(ks, (m - s) * scale, (m + s) * scale, color=color, alpha=0.15, lw=0)
    return ks, m, s


def kaxis(a):
    a.set_xscale("log")
    a.set_xticks(KS_LABEL, [str(k) for k in KS_LABEL])
    a.minorticks_off()
    a.set_xlabel("width $k$")


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)
    print("wrote", FIG / name)


head_err = lambda r: final(r)["head_err"]
probe_err = lambda r: final(r)["probe_err"][-1]
seen_err = lambda r: final(r)["probe_seen_err"]
es_err = lambda r: 1 - r["best_val"]["test_acc"]
gap = lambda r: final(r)["head_err"] - final(r)["probe_err"][-1]


def fig_baseline():
    g = sweep("E0")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    line(ax[0], g, head_err, HEAD, "end of training")
    line(ax[0], g, es_err, ES, "early-stopped (val)", ls=":")
    ax[0].set(ylabel="test error (%)", title="(a) model-wise double descent")
    ax[0].legend(fontsize=7)
    line(ax[1], g, lambda r: 1 - r["final"]["train_acc"], "k", "train error (noisy labels)")
    line(ax[1], g, lambda r: r["final"]["noisy_fit"], "#7d3c98", "noisy labels memorised", ls="--")
    ax[1].set(ylabel="%", title="(b) fit of the training set")
    ax[1].legend(fontsize=6.5, loc="center right")
    for a in ax[:2]:
        kaxis(a)
    # model x epoch heatmap (mean over seeds)
    ks = list(g)
    ep = np.array(g[ks[0]][0]["curves"]["epoch"])
    M = np.array([np.mean([1 - np.array(r["curves"]["test_acc"]) for r in g[k]], 0) for k in ks]) * 100
    im = ax[2].pcolormesh(ep, np.arange(len(ks)), M, shading="nearest", cmap="viridis")
    ax[2].set(xscale="log", xlabel="epoch", ylabel="width $k$", title="(c) test error (%), width × epoch")
    ax[2].set_yticks(range(len(ks)), ks, fontsize=6)
    fig.colorbar(im, ax=ax[2], pad=0.02)
    save(fig, "fig1_baseline")


def fig_probe():
    g = sweep("E0")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
    line(ax[0], g, head_err, HEAD, "network head")
    line(ax[0], g, probe_err, PROBE, "probe (unseen clean data)")
    line(ax[0], g, seen_err, SEEN, "probe (seen clean train data)", ls="--", band=False)
    line(ax[0], g, es_err, ES, "early-stopped head", ls=":", band=False)
    ax[0].set(ylabel="test error (%)", title="(a) head vs. linear probe, end of training")
    ax[0].legend(fontsize=6, loc="upper right", handlelength=1.8)
    line(ax[1], g, gap, HEAD, "head − probe (left)")
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set(ylabel="test error gap (%)", title="(b) error added by the head")
    tw = ax[1].twinx()
    line(tw, g, lambda r: r["final"]["noisy_fit"], "k", "noisy labels memorised (right)", ls=":", marker="", band=False)
    tw.set_ylim(0, 105)
    tw.set_ylabel("noisy labels memorised (%)")
    tw.spines["right"].set_visible(True)
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = tw.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper left")
    for i, c in enumerate(["#d7bde2", "#a569bd", "#6c3483", PROBE]):
        line(ax[2], g, lambda r, i=i: final(r)["probe_err"][i], c, f"stage {i + 1}", band=False)
    ax[2].set(ylabel="probe test error (%)", title="(c) probes on every stage")
    ax[2].legend(fontsize=6.5, ncol=2, loc="upper right")
    ax[2].set_ylim(top=ax[2].get_ylim()[1] + 8)
    for a in ax:
        kaxis(a)
    save(fig, "fig2_probe")


def _panel_pair(settings, name, title_fmt):
    """settings: list of (label, {k: runs}). Left: head (solid) and probe (dashed); right: gap."""
    cols = ["#f5b041", "#e67e22", "#a04000"]
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for (lab, g), c in zip(settings, cols):
        line(ax[0], g, head_err, c, band=False)
        line(ax[0], g, probe_err, c, ls="--", marker="s", band=False)
        line(ax[1], g, gap, c, lab)
    ax[0].set(ylabel="test error (%)", title=title_fmt[0])
    ax[1].set(ylabel="head − probe (%)", title=title_fmt[1])
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[0].plot([], [], "-", color="gray", label="network head")
    ax[0].plot([], [], "--", color="gray", label="linear probe")
    ax[0].legend(fontsize=6.5, loc="upper right")
    ax[1].legend(fontsize=6.5, loc="upper left")
    for a in ax:
        kaxis(a)
    save(fig, name)


def fig_noise():
    _panel_pair([("p=0", sweep("E2_noise", noise=0.0)), ("p=0.1", sweep("E2_noise", noise=0.1)),
                 ("p=0.2", sweep("E0"))], "fig3_noise",
                ("(a) label noise $p$: head (solid), probe (dashed)", "(b) error added by the head"))


def fig_size():
    _panel_pair([("n=10k", sweep("E4_size", n_train=10000)), ("n=20k", sweep("E4_size", n_train=20000)),
                 ("n=40k", sweep("E0"))], "fig4_size",
                ("(a) training-set size $n$ ($p$=0.2)", "(b) error added by the head"))


def fig_epochs(show=(8, 16, 64)):
    g = sweep("E0")
    fig, axs = plt.subplots(1, len(show), figsize=(5.2, 1.9), sharey=True)
    for a, k in zip(axs, show):
        rs = [r for r in g[k] if sum(e.startswith("ep") for e in r["probe"]) > 2]
        eps = sorted(int(e[2:]) for e in rs[0]["probe"] if e.startswith("ep"))
        for key, c, lab in [("head_err", HEAD, "head"), (None, PROBE, "probe")]:
            v = np.array([[(r["probe"][f"ep{e}"]["head_err"] if key else r["probe"][f"ep{e}"]["probe_err"][-1])
                           for e in eps] for r in rs]) * 100
            a.plot(eps, v.mean(0), "-o", color=c, ms=2.5, lw=1.2, label=lab)
            if len(v) > 1:
                a.fill_between(eps, v.mean(0) - v.std(0, ddof=1), v.mean(0) + v.std(0, ddof=1), color=c, alpha=0.15, lw=0)
        a.set(xscale="log", xlabel="epoch", title=f"$k$={k}")
    axs[0].set_ylabel("test error (%)")
    axs[0].legend(fontsize=7)
    save(fig, "fig5_epochs")


def pm(v, scale=100, digits=1):
    v = np.asarray(v, float) * scale
    s = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{digits}f} $\\pm$ {s:.{digits}f}"


def table_remedies(widths=(6, 16, 64)):
    """Test error at a width before, at and after the peak, for every way of getting rid of the peak."""
    g0 = sweep("E0")
    gf = group(load("E5_fair"))
    rows = [("Network head, end of training", lambda k: [head_err(r) for r in g0[k]]),
            ("Early stopping on val (no extra data)", lambda k: [es_err(r) for r in g0[k]]),
            (f"Ensemble of the {min(len(v) for v in g0.values())} seeds (that many $\\times$ compute)",
             lambda k: [bias_variance(g0[k])["err_ensemble"]] if len(g0[k]) > 1 else []),
            ("Train on 40k noisy + 5k clean (head)", lambda k: [1 - r["final"]["test_acc"] for r in gf.get(k, [])]),
            ("Linear probe on frozen features (5k clean)", lambda k: [probe_err(r) for r in g0[k]]),
            ("Linear probe, fitted on seen clean train data", lambda k: [seen_err(r) for r in g0[k]])]
    lines = ["\\begin{tabular}{l" + "c" * len(widths) + "}", "\\toprule",
             "Test error (\\%) & " + " & ".join(f"$k={k}$" for k in widths) + " \\\\", "\\midrule"]
    for name, fn in rows:
        cells = []
        for k in widths:
            v = fn(k) if k in g0 else []
            cells.append(pm(v) if len(v) > 1 else (f"{100 * v[0]:.1f}" if len(v) == 1 else "--"))
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "remedies.tex").write_text("\n".join(lines) + "\n")
    print("wrote", TAB / "remedies.tex")


def numbers():
    """LaTeX macros with the headline numbers, so the text never goes stale."""
    out = {}
    g = sweep("E0")
    ks, hm, _ = stat(g, head_err)
    _, pmn, _ = stat(g, probe_err)
    _, gm, _ = stat(g, gap)
    # first local minimum of the head curve, then the peak = maximum to its right
    left = next(j for j in range(len(hm) - 1) if hm[j] < hm[j + 1])
    i = left + int(np.argmax(hm[left:]))
    out.update(PeakK=int(ks[i]), PeakHead=hm[i] * 100, PeakProbe=pmn[i] * 100, PeakGap=gm[i] * 100,
               MinLeftK=int(ks[left]), MinLeftHead=hm[left] * 100, BigHead=hm[-1] * 100, BigProbe=pmn[-1] * 100,
               BigGap=gm[-1] * 100, MaxGap=gm.max() * 100, MaxGapK=int(ks[int(np.argmax(gm))]),
               PeakHeight=(hm[i] - hm[left]) * 100,
               ProbeBump=max(0.0, (pmn[left:i + 1].max() - pmn[left]) * 100),
               NSeeds=min(len(v) for v in g.values()), SmallHead=hm[0] * 100,
               PeakMem=stat(g, lambda r: r["final"]["noisy_fit"])[1][i] * 100)
    def peak_k(g):
        _, h, _ = stat(g, head_err)
        ks_ = list(g)
        l = next(j for j in range(len(h) - 1) if h[j] < h[j + 1])
        return int(ks_[l + int(np.argmax(h[l:]))])
    out["PeakKnTen"] = peak_k(sweep("E4_size", n_train=10000))
    out["PeakKnTwenty"] = peak_k(sweep("E4_size", n_train=20000))
    out["PeakKpOne"] = peak_k(sweep("E2_noise", noise=0.1))
    out["MaxGappOne"] = stat(sweep("E2_noise", noise=0.1), gap)[1].max() * 100
    out["CleanBigHead"] = stat(sweep("E2_noise", noise=0.0), head_err)[1][list(sweep("E2_noise", noise=0.0)).index(64)] * 100
    all_runs = [r for e in ("E0", "E2_noise", "E4_size", "E5_fair") for r in load(e)]
    out["NRuns"] = len(all_runs)
    out["GPUHours"] = sum(r["seconds"] for r in all_runs) / 3600
    g00 = sweep("E2_noise", noise=0.0)
    _, gm0, _ = stat(g00, gap)
    out["NoNoiseMaxAbsGap"] = np.abs(gm0).max() * 100
    corr = np.corrcoef(stat(g, gap)[1], stat(g, lambda r: r["final"]["noisy_fit"])[1])[0, 1]
    out["GapMemCorr"] = corr
    lines = []
    for k, v in out.items():
        if isinstance(v, (int, np.integer)):
            val = str(int(v))
        else:
            val = f"{v:.2f}" if k == "GapMemCorr" else f"{v:.1f}"
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    (TAB / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("wrote", TAB / "numbers.tex")
    for l in lines:
        print("  ", l)


if __name__ == "__main__":
    fig_baseline()
    fig_probe()
    fig_noise()
    fig_size()
    fig_epochs()
    table_remedies()
    numbers()
