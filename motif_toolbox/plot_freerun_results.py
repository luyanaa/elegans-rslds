"""Visualize gKDR-GMM vs rSLDS free-running simulations (24 samples).

Two aspects, both from the stored bake-off artifacts:
  1. raw     — the free-run in the raw cell space (lattice frames)
  2. tderica — the free-run in the TDE-RICA 14-D component space
               (metrics parsed from the per-sample compare_tderica JSONs)

Inputs (all produced by evaluate_samples.py / the Octave batch):
  data/gkdr_work/common_data/sample<N>_data.mat
  data/gkdr_work/simulation_results/indirect_k30_tau10_K{K}_kGMM2/
      sample<N>_freerun1_savedata.mat
  results/bakeoff/rslsd_freerun_sample<N>_K{K}.npz
  results/bakeoff/compare_tderica_sample<N>.json + _comps.npz

Outputs (results/):
  fig_raw_trajectories_sample<N>.png   example-cell free-run traces
  fig_raw_statespace_sample<N>.png     raw PCA + per-cell z-score heatmaps
  fig_raw_aggregate_24samples.png      raw std/A CF corr/overlap summary
  fig_tderica_trajectories_sample<N>.png  14 component traces + std ratio
  fig_tderica_metrics_24samples.png    all 10 metrics, mean ± SD
  fig_tderica_persample_heatmap.png    per-sample metric values
"""
import argparse
import json
import os

import numpy as np
import scipy.io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import paths

WORK = str(paths.gkdr_work())
RESULTS = str(paths.results_dir("bakeoff"))

GKDR_K = (3, 4, 5)
RSLSD_K = (4, 6)
MODELS = [f"gkdr{k}" for k in GKDR_K] + [f"rslsd{k}" for k in RSLSD_K]
LABELS = {f"gkdr{k}": f"gKDR K={k}" for k in GKDR_K}
LABELS.update({f"rslsd{k}": f"rSLDS K={k}" for k in RSLSD_K})
COLORS = {"gkdr3": "#1f77b4", "gkdr4": "#6baed6", "gkdr5": "#08519c",
          "rslsd4": "#e6550d", "rslsd6": "#d62728"}
LSTYLE = {"gkdr3": "-", "gkdr4": "--", "gkdr5": ":",
          "rslsd4": "-", "rslsd6": "--"}
REAL_C = "#333333"
MAIN_SIMS = ("gkdr3", "rslsd6")   # best free-run per family

# per-sample TDE-RICA metrics: key -> (JSON path, title, direction)
METRICS = [
    ("w1", "distribution.wasserstein_global",
     "Sliced Wasserstein $\\downarrow$", "low"),
    ("kl", "distribution.kl_divergence",
     "Mean per-comp KL $\\downarrow$", "low"),
    ("kt", "dynamics.kernel_transition",
     "Kernel transition $\\downarrow$", "low"),
    ("dtw", "time_alignment.dtw_distance", "DTW $\\downarrow$", "low"),
    ("frechet", "Bakeoff frechet", None, None),   # filled below
    ("jac", "dynamics.local_jacobian.jacobian_distance",
     "Local Jacobian $\\downarrow$", "low"),
    ("corr_mse", "bakeoff_extras.corr_mse",
     "Corr-matrix MSE $\\downarrow$", "low"),
    ("std_ratio", "bakeoff_extras.std_ratio",
     "Std ratio (1 ideal)", "one"),
    ("tail", "bakeoff_extras.tail_decay",
     "Tail decay (1 ideal)", "one"),
    ("ov", "bakeoff_extras.range_overlap",
     "Range overlap $\\uparrow$", "high"),
]
METRICS[4] = ("frechet", "time_alignment.frechet_distance",
              "Frechet $\\downarrow$", "low")
HEATMAP_METRICS = ["w1", "kl", "kt", "frechet", "corr_mse", "jac"]


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def load_raw_sample(s):
    """Raw lattice + all free-runs of sample s -> (names, {model: (real, sim)})."""
    cd = scipy.io.loadmat(f"{WORK}/common_data/sample{s}_data.mat")
    names = [str(x[0]) for x in cd["targetcellnames"].ravel()]
    out = {}
    for K in GKDR_K:
        m = scipy.io.loadmat(
            f"{WORK}/simulation_results/indirect_k30_tau10_K{K}_kGMM2/"
            f"sample{s}_freerun1_savedata.mat")
        rp = m["real_predict"]
        nre = len(m["Tc_real"].ravel())
        salt = rp.shape[1] > len(names)
        real = rp[:nre, 1:] if salt else rp[:nre]
        sim = rp[nre:, 1:] if salt else rp[nre:]
        out[f"gkdr{K}"] = (np.asarray(real, float), np.asarray(sim, float))
    for K in RSLSD_K:
        d = np.load(f"{RESULTS}/rslsd_freerun_sample{s}_K{K}.npz",
                    allow_pickle=True)
        out[f"rslsd{K}"] = (np.asarray(d["real_lat"], float),
                            np.asarray(d["sim"], float))
    return names, out


def _acf(x, lags=20):
    x = x - x.mean()
    v = float((x * x).mean())
    if v <= 0:
        return np.full(lags, np.nan)
    return np.array([float((x[:-t] * x[t:]).mean() / v)
                     for t in range(1, lags + 1)])


def raw_stats(real, sim, lags=20):
    """Cell-space free-run diagnostics for one (real, sim) pair."""
    std_cells = sim.std(0) / (real.std(0) + 1e-12)
    lo = np.maximum(real.min(0), sim.min(0))
    hi = np.minimum(real.max(0), sim.max(0))
    span = np.maximum(real.max(0), sim.max(0)) - np.minimum(real.min(0),
                                                             sim.min(0))
    overlap = np.clip(hi - lo, 0, None) / (span + 1e-12)
    corr_mse = float(np.nanmean((np.corrcoef(real.T)
                                 - np.corrcoef(sim.T)) ** 2))
    acf_real = np.nanmean([_acf(real[:, j], lags)
                           for j in range(real.shape[1])], axis=0)
    acf_sim = np.nanmean([_acf(sim[:, j], lags)
                          for j in range(sim.shape[1])], axis=0)
    return dict(std_cells=std_cells, overlap=float(np.mean(overlap)),
                corr_mse=corr_mse, acf_real=acf_real, acf_sim=acf_sim)


def build_raw_tables(samples):
    """tables[s][model] = raw_stats; tables[s]['real'] = {'acf': ...}."""
    tables = {}
    for s in samples:
        names, sims = load_raw_sample(s)
        real = sims["gkdr3"][0]
        tables[s] = {"n_cells": len(names), "names": names}
        for m, (r, sim) in sims.items():
            assert np.allclose(r, real, atol=1e-8), f"sample {s}: real mismatch"
            tables[s][m] = raw_stats(r, sim)
        tables[s]["real"] = {"acf": tables[s]["gkdr3"]["acf_real"]}
        print(f"raw sample {s}: {len(names)} cells")
    return tables


def _get(row, path):
    v = row
    for p in path.split("."):
        v = v[p]
    return v


def build_tderica_tables(samples):
    """tables[s][model][metric_key] -> float, from per-sample JSONs."""
    tables = {}
    for s in samples:
        with open(f"{RESULTS}/compare_tderica_sample{s}.json") as f:
            row = json.load(f)
        tables[s] = {}
        for m in MODELS:
            rep = row[m]
            tables[s][m] = {}
            for key, path, _, _ in METRICS:
                v = _get(rep, path)
                if isinstance(v, list):
                    v = float(np.mean(v))
                tables[s][m][key] = float(v)
    return tables


# --------------------------------------------------------------------------
# aspect 1: raw free-run figures
# --------------------------------------------------------------------------
def fig_raw_trajectories(s, names, sims, outdir, n_show=12):
    real = sims["gkdr3"][0]
    n_real = len(real)
    n_sim = sims["gkdr3"][1].shape[0]
    t_real = np.arange(n_real)
    t_sim = n_real + np.arange(n_sim)
    std = real.std(0)
    cells = np.argsort(std)[::-1][:n_show]

    nrow, ncol = 4, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 9.5), sharex=True,
                             constrained_layout=True)
    for ax, j in zip(axes.ravel(), cells):
        ax.plot(t_real, real[:, j], color=REAL_C, lw=0.9,
                label="real lattice (training)")
        for m in MAIN_SIMS:
            ax.plot(t_sim, sims[m][1][:, j], color=COLORS[m],
                    ls=LSTYLE[m], lw=0.9, label=f"{LABELS[m]} free-run")
        ax.axvline(n_real, color="k", ls="--", lw=0.7, alpha=0.6)
        ax.set_title(f"{names[j]}  (real $\\sigma$={std[j]:.2f})", fontsize=9)
        ax.margins(x=0.01)
    for ax in axes[-1]:
        ax.set_xlabel("lattice frame")
    for ax in axes[:, 0]:
        ax.set_ylabel("activity")
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(
        f"Raw free-run (cell space), sample #{s}: real lattice ends, "
        f"dashed line = free-run start (last 30 frames = context)",
        fontsize=11)
    out = os.path.join(outdir, f"fig_raw_trajectories_sample{s}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


def fig_raw_statespace(s, names, sims, outdir):
    real = sims["gkdr3"][0]
    n_real = len(real)
    mu, sd = real.mean(0), real.std(0) + 1e-12

    def std_proj(X):
        return (X - mu) / sd

    from numpy.linalg import svd
    Z = std_proj(real)
    _, S, Vt = svd(Z - Z.mean(0), full_matrices=False)
    W = Vt[:2]
    proj = lambda X: std_proj(X) @ W.T  # noqa: E731
    var_exp = (S ** 2 / (S ** 2).sum())[:2] * 100

    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0],
                          width_ratios=[2, 1, 1], wspace=0.06)
    ax = fig.add_subplot(gs[0, :])
    P0 = proj(real)
    ax.plot(P0[:, 0], P0[:, 1], ".", ms=2, color=REAL_C, alpha=0.3,
            label=f"real lattice ({n_real} frames)")
    for m in MODELS:
        P = proj(sims[m][1])[::3]
        ax.plot(P[:, 0], P[:, 1], color=COLORS[m], ls=LSTYLE[m], lw=0.8,
                alpha=0.55, label=LABELS[m])
        ax.plot(P[0, 0], P[0, 1], "o", color=COLORS[m], ms=4)
        ax.plot(P[-1, 0], P[-1, 1], "X", color=COLORS[m], ms=6)
    ax.legend(fontsize=8, ncol=6, loc="best")
    ax.set_xlabel(f"PC1 ({var_exp[0]:.0f}% var)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.0f}% var)")
    ax.set_title("Raw cell space (PCA fit on standardized real): "
                 "free-run trajectories, o = start, X = end", fontsize=10)

    order = np.argsort(real.std(0))[::-1]
    panels = ["real", MAIN_SIMS[0], MAIN_SIMS[1]]
    im = None
    for i, item in enumerate(panels):
        axh = fig.add_subplot(gs[1, i])
        if item == "real":
            X, t0, title = std_proj(real), 0, f"real lattice ({n_real})"
        else:
            X, t0, title = (std_proj(sims[item][1]), n_real,
                            f"{LABELS[item]} free-run")
        im = axh.imshow(np.clip(X[:, order], -3, 3).T, aspect="auto",
                        cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
                        extent=[t0, t0 + len(X), len(order), 0])
        axh.set_title(title, fontsize=9)
        axh.set_xlabel("lattice frame")
        axh.axvline(n_real, color="k", ls="--", lw=0.6, alpha=0.6)
    fig.colorbar(im, ax=[fig.axes[-3], fig.axes[-2], fig.axes[-1]],
                 shrink=0.85, label="z-score (clipped ±3)")
    fig.axes[-3].set_ylabel("cell (sorted by real $\\sigma$)")
    fig.suptitle(f"Raw free-run, sample #{s}: per-cell z-scored activity",
                 fontsize=11)
    out = os.path.join(outdir, f"fig_raw_statespace_sample{s}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


def fig_raw_aggregate(tables, outdir):
    samples = list(tables)
    lags = np.arange(1, 21)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    ax = axes[0, 0]
    data = [np.concatenate([tables[s][m]["std_cells"] for s in samples])
            for m in MODELS]
    parts = ax.violinplot(data, showmedians=True)
    for pc, m in zip(parts["bodies"], MODELS):
        pc.set_facecolor(COLORS[m])
        pc.set_alpha(0.6)
    for key in ("cmedians", "cbars", "cmins", "cmaxes"):
        parts[key].set_color("k")
        parts[key].set_linewidth(0.7)
    ax.axhline(1, color="k", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_ylim(2e-2, 5e2)
    ax.set_xticks(range(1, len(MODELS) + 1))
    ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=20, ha="right",
                       fontsize=8)
    ax.set_ylabel("sim std / real std (per cell)")
    ax.set_title("Raw per-cell std ratio (pooled over 24 samples)", fontsize=10)

    ax = axes[0, 1]
    ra = np.array([tables[s]["real"]["acf"] for s in samples])
    rm = np.nanmean(ra, axis=0)
    rs = np.nanstd(ra, axis=0)
    ax.plot(lags, rm, color=REAL_C, lw=2, label="real lattice")
    ax.fill_between(lags, rm - rs, rm + rs, color=REAL_C, alpha=0.15)
    for m in MODELS:
        a = np.array([tables[s][m]["acf_sim"] for s in samples])
        am = np.nanmean(a, axis=0)
        ax.plot(lags, am, color=COLORS[m], ls=LSTYLE[m], lw=1.2, label=LABELS[m])
        ax.fill_between(lags, am - np.nanstd(a, axis=0),
                        am + np.nanstd(a, axis=0), color=COLORS[m], alpha=0.10)
    ax.set_xlabel("lag (lattice frames, $\\Delta t$=5 raw frames)")
    ax.set_ylabel("mean autocorrelation over cells")
    ax.legend(fontsize=8)
    ax.set_title("Raw autocorrelation of free-runs (mean $\\pm$ SD over 24 "
                 "samples)", fontsize=10)

    def _box(ax, key, title, log=False):
        vals = [[tables[s][m][key] for s in samples] for m in MODELS]
        bp = ax.boxplot(vals, positions=range(1, len(MODELS) + 1), widths=0.6,
                        patch_artist=True, showfliers=False)
        rng = np.random.default_rng(0)
        for i, (m, v) in enumerate(zip(MODELS, vals)):
            bp["boxes"][i].set_facecolor(COLORS[m])
            bp["boxes"][i].set_alpha(0.5)
            bp["medians"][i].set_color("k")
            ax.plot(i + 1 + rng.uniform(-0.14, 0.14, len(v)), v, ".", ms=3,
                    color="k", alpha=0.6)
        ax.set_xticks(range(1, len(MODELS) + 1))
        ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=20,
                           ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        if log:
            ax.set_yscale("log")

    _box(axes[1, 0], "corr_mse",
         "Raw corr-matrix MSE per sample (24 dots)")
    _box(axes[1, 1], "overlap", "Raw range overlap per sample (24 dots)")
    fig.suptitle("Raw cell-space free-run diagnostics, all 24 samples "
                 "(real lattice vs 601-frame free-run)", fontsize=11)
    out = os.path.join(outdir, "fig_raw_aggregate_24samples.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------
# aspect 2: TDE-RICA figures
# --------------------------------------------------------------------------
def fig_tderica_trajectories(s, outdir):
    d = np.load(f"{RESULTS}/compare_tderica_sample{s}_comps.npz")
    comp_real = d["comp_real"]
    n_real, n_comp = comp_real.shape
    t_real = np.arange(n_real)
    t_sim = n_real + np.arange(len(d[MAIN_SIMS[0]]))

    fig, axes = plt.subplots(5, 3, figsize=(15, 12), constrained_layout=True)
    xmax = n_real + len(d[MAIN_SIMS[0]])
    for c in range(n_comp):
        ax = axes.ravel()[c]
        ax.plot(t_real, comp_real[:, c], color=REAL_C, lw=0.8, label="real")
        for m in MAIN_SIMS:
            ax.plot(t_sim, d[m][:, c], color=COLORS[m], ls=LSTYLE[m], lw=0.8,
                    label=LABELS[m])
        ax.axvline(n_real, color="k", ls="--", lw=0.6, alpha=0.6)
        ax.set_title(f"comp {c + 1}", fontsize=9)
        ax.set_xlim(0, xmax)
        ax.margins(y=0.08)
    axes[0, 0].legend(fontsize=7, loc="best")

    ax = axes.ravel()[n_comp]
    x = np.arange(n_comp)
    w = 0.4
    for i, m in enumerate(MAIN_SIMS):
        r = np.array([np.std(d[m][:, c]) / (np.std(comp_real[:, c]) + 1e-12)
                      for c in range(n_comp)])
        ax.bar(x + (i - 0.5) * w, r, w, color=COLORS[m], alpha=0.8,
               label=LABELS[m])
    ax.axhline(1, color="k", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c + 1) for c in range(n_comp)], fontsize=7)
    ax.set_title("per-comp std ratio (sim/real)", fontsize=9)
    ax.set_xlabel("component")
    ax.legend(fontsize=7)

    for ax in axes[-1][:2]:
        ax.set_xlabel("frame (component space)")
    fig.suptitle(f"TDE-RICA 14-D component space, sample #{s}: real vs "
                 f"free-run trajectories (dashed = free-run start)",
                 fontsize=11)
    out = os.path.join(outdir, f"fig_tderica_trajectories_sample{s}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


def fig_tderica_metrics(tables, outdir):
    samples = list(tables)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)
    for ax, (key, _, title, direction) in zip(axes.ravel(), METRICS):
        vals = [np.array([tables[s][m][key] for s in samples])
                for m in MODELS]
        mean = [v.mean() for v in vals]
        err = [v.std(ddof=1) for v in vals]
        ax.bar(range(len(MODELS)), mean, yerr=err, capsize=3,
               color=[COLORS[m] for m in MODELS], alpha=0.85)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=25,
                           ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        if direction == "one":
            ax.axhline(1, color="k", ls=":", lw=1)
    fig.suptitle("TDE-RICA similarity metrics (component space), "
                 "mean $\\pm$ SD over 24 samples", fontsize=12)
    out = os.path.join(outdir, "fig_tderica_metrics_24samples.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


def fig_tderica_persample(tables, outdir):
    samples = list(tables)
    title_of = {k: t for k, _, t, _ in METRICS}
    fig, axes = plt.subplots(2, 3, figsize=(16, 13), constrained_layout=True)
    for ax, key in zip(axes.ravel(), HEATMAP_METRICS):
        A = np.array([[tables[s][m][key] for m in MODELS] for s in samples])
        A0 = (A - A.min()) / (A.max() - A.min() + 1e-12)
        im = ax.imshow(A0, cmap="RdYlBu_r", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=30,
                           ha="right", fontsize=8)
        ax.set_yticks(range(len(samples)))
        ax.set_yticklabels([f"#{s}" for s in samples], fontsize=6)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.5, color="k")
        fig.colorbar(im, ax=ax, shrink=0.75,
                     label="min-max (blue = best)")
        ax.set_title(title_of[key], fontsize=10)
    fig.suptitle("TDE-RICA metrics per sample (24 samples $\\times$ 5 model "
                 "configs); all axes: lower is better", fontsize=12)
    out = os.path.join(outdir, "fig_tderica_persample_heatmap.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="1-24")
    ap.add_argument("--detail", type=int, default=1,
                    help="sample for the single-sample detail figures")
    ap.add_argument("--outdir", default=RESULTS)
    args = ap.parse_args(argv)

    if "-" in args.samples:
        a, b = args.samples.split("-")
        samples = list(range(int(a), int(b) + 1))
    else:
        samples = [int(x) for x in args.samples.split(",")]
    os.makedirs(args.outdir, exist_ok=True)

    print("== raw tables ==")
    raw = build_raw_tables(samples)
    print("== tderica tables ==")
    td = build_tderica_tables(samples)

    _, sims = load_raw_sample(args.detail)
    names = raw[args.detail]["names"]
    fig_raw_trajectories(args.detail, names, sims, args.outdir)
    fig_raw_statespace(args.detail, names, sims, args.outdir)
    fig_raw_aggregate(raw, args.outdir)
    fig_tderica_trajectories(args.detail, args.outdir)
    fig_tderica_metrics(td, args.outdir)
    fig_tderica_persample(td, args.outdir)

    # console summary
    print("\n== raw summary (means over samples) ==")
    hdr = "model      std_mean  std_med  overlap  corr_mse  acf@1  acf@5  div"
    print(hdr)
    for m in MODELS:
        sr = np.mean([raw[s][m]["std_cells"].mean() for s in samples])
        smed = np.median([np.median(raw[s][m]["std_cells"]) for s in samples])
        div = sum(1 for s in samples
                  if np.median(raw[s][m]["std_cells"]) > 3)
        ov = np.mean([raw[s][m]["overlap"] for s in samples])
        cm = np.mean([raw[s][m]["corr_mse"] for s in samples])
        a1 = np.nanmean([raw[s][m]["acf_sim"][0] for s in samples])
        a5 = np.nanmean([raw[s][m]["acf_sim"][4] for s in samples])
        print(f"{LABELS[m]:10s} {sr:8.3f}  {smed:7.3f}  {ov:7.3f}  {cm:8.4f}  "
              f"{a1:5.3f}  {a5:5.3f}  {div:3d}")
    rm = np.nanmean([raw[s]["real"]["acf"][0] for s in samples])
    r5 = np.nanmean([raw[s]["real"]["acf"][4] for s in samples])
    print(f"{'real':10s} {1.0:8.3f}  {1.0:7.3f}  {1.0:7.3f}  {0.0:8.4f}  "
          f"{rm:5.3f}  {r5:5.3f}    0")


if __name__ == "__main__":
    main()
