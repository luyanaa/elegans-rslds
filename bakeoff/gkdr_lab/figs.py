"""Figures for the gKDR-GMM estimation study.

Saves PNGs to bakeoff/results/figs/ and prints them (attached to the chat).
Subcommands: family (C), rows (A/B), stability (sample 17), modes (sampling).
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gkdr as G

ROOT = "/Users/yanlu/Documents/elegans/bakeoff"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)
C_MAIN = "#1f77b4"
C_ACC = "#d62728"
C_MUTED = "#888888"


def _save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(path)
    return fig


# --------------------------------------------------------------------------
def fig_family():
    d = json.load(open(os.path.join(RES, "gkdr_lab_c.json")))
    names = ["GMM2", "GMM1", "kNN10", "ridge"]
    labels = ["GMM2\n(delivered)", "GMM1", "kNN(10)", "ridge"]
    r2 = [d[n]["r2_med"] for n in names]
    q10 = [d[n]["r2_q10"] for n in names]
    std = [d[n]["std_ratio"] for n in names]
    lag = [d[n]["lag1"] for n in names]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    y = np.arange(len(names))[::-1]
    ax[0].barh(y, r2, color=C_MAIN, height=.55)
    ax[0].plot(q10, y, "|", color=C_ACC, ms=14, mew=2, label="q10 (10th pct)")
    for yi, v, q in zip(y, r2, q10):
        ax[0].text(v + .008, yi, f"{v:.3f}", va="center", fontsize=9)
    ax[0].set_yticks(y, labels, fontsize=9)
    ax[0].set_xlim(0, 0.5)
    ax[0].set_xlabel("held-out one-step $R^2$ (median over 50 targets)")
    ax[0].set_title("C: predictive accuracy is family-independent", fontsize=10)
    ax[0].legend(loc="lower right", fontsize=8, frameon=False)
    ax[0].grid(axis="x", alpha=.25)

    ax[1].axvline(1.0, color=C_MUTED, ls=":", lw=1)
    ax[1].axhline(0.706, color=C_MUTED, ls=":", lw=1)
    ax[1].scatter([1.0], [0.706], marker="*", s=220, color="k", zorder=5,
                  label="real lattice")
    for n, lab, x, yy in zip(names, labels, std, lag):
        ax[1].scatter([x], [yy], s=70, zorder=4)
        ax[1].annotate(lab.replace("\n", " "), (x, yy), textcoords="offset points",
                       xytext=(7, 4), fontsize=8)
    ax[1].set_xlabel("free-run std ratio  (ideal 1.0)")
    ax[1].set_ylabel("free-run lag-1")
    ax[1].set_title("each family fails in a different direction", fontsize=10)
    ax[1].set_xlim(0.55, 1.35)
    ax[1].set_ylim(0.55, 0.90)
    ax[1].grid(alpha=.25)
    fig.tight_layout()
    return _save(fig, "fig1_family.png")


# --------------------------------------------------------------------------
def _arm(name):
    d = os.path.join(RES, "gkdr_lab_arms", name)
    met = {int(f.split("sample")[1].split("_")[0]): json.load(open(f))
           for f in glob.glob(d + "/sample*_metrics.json")}
    q = {int(f.split("sample")[1].split("_")[0]): json.load(open(f))
         for f in glob.glob(d + "/sample*_quick.json")}
    return met, q


def fig_rows():
    m200, q200 = _arm("200")
    m400, q400 = _arm("400")
    mall, qall = _arm("all")
    keys = ("frechet", "dtw", "w1", "kt", "corr_mse")
    fn = {
        "frechet": lambda x: x["time_alignment"]["frechet_distance"],
        "dtw": lambda x: x["time_alignment"]["dtw_distance"],
        "w1": lambda x: x["distribution"]["wasserstein_global"],
        "kt": lambda x: x["dynamics"]["kernel_transition"],
        "corr_mse": lambda x: x["bakeoff_extras"]["corr_mse"],
    }
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))

    a = np.array([fn["frechet"](m200[s]) for s in sorted(m200)])
    b = np.array([fn["frechet"](m400[s]) for s in sorted(m400)])
    lo, hi = 0.35, 3.2
    ax[0].plot([lo, hi], [lo, hi], color=C_MUTED, ls="--", lw=1)
    ax[0].scatter(a, b, s=26, color=C_MAIN)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi)
    ax[0].set_xlabel("Fréchet, 200 rows")
    ax[0].set_ylabel("Fréchet, 400 rows")
    ax[0].set_title(f"paired, n=24: 400 rows better on {(b < a).mean()*100:.0f}%",
                    fontsize=10)
    ax[0].grid(alpha=.25, which="both")

    xs = [0, 1, 2]
    lbl = ["200", "400", "all"]
    for k, c in zip(keys, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]):
        v = [np.mean([fn[k](m[s]) for s in m]) for m in (m200, m400, mall)]
        ax[1].plot(xs, np.array(v) / v[0], "-o", color=c, label=k, lw=1.6, ms=5)
    ax[1].axhline(1.0, color=C_MUTED, ls=":", lw=1)
    ax[1].set_xticks(xs, lbl)
    ax[1].set_ylabel("value relative to the 200-row arm")
    ax[1].set_xlabel("training rows")
    ax[1].set_title("marginal / transition errors fall monotonically", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)
    ax[1].grid(alpha=.25)

    for q, c, lab in ((q200, "#1f77b4", "200"), (q400, "#ff7f0e", "400"),
                      (qall, "#2ca02c", "all")):
        v = [np.mean([q[s]["lag1"] for s in q]), np.mean([q[s]["std_ratio"] for s in q])]
        ax[2].scatter(v[0], v[1], s=60, color=c, label=f"{lab} rows")
    ax[2].scatter([0.620], [1.0], marker="*", s=240, color="k", label="real")
    ax[2].set_xlabel("free-run lag-1  (real 0.62)")
    ax[2].set_ylabel("per-cell std ratio  (real 1.0)")
    ax[2].set_xlim(0.2, 0.7)
    ax[2].set_ylim(0.6, 1.7)
    ax[2].set_title("the cost: tempo gets worse", fontsize=10)
    ax[2].legend(fontsize=8, frameon=False)
    ax[2].grid(alpha=.25)
    fig.tight_layout()
    return _save(fig, "fig2_rows.png")


# --------------------------------------------------------------------------
def _build_models(sid, rows):
    import kdr as K
    s = G.load_sample(sid)
    lags, Y, idx = G.design(s)
    n = len(idx)
    tr = np.arange(n) if rows <= 0 or rows >= n else G.subsample_rows(n, rows)
    Bs, gms, selis = [], [], []
    for t in range(len(s["names"])):
        sel = G.select_sources(s, t)
        X = lags[:, sel, :].reshape(n, -1)
        Xtr, ytr = X[tr], Y[tr, t]
        sgx = max(K.median_dist(Xtr), np.sqrt(np.finfo(float).eps))
        sgy = max(K.median_dist(ytr), np.sqrt(np.finfo(float).eps))
        B, _, _, _, _ = K.kernel_deriv_chol(Xtr, ytr, 3, sgx, sgy, G.EPS)
        Bs.append(B)
        gms.append(G.gmm_fit(np.column_stack([Xtr @ B, ytr])))
        selis.append(sel)
    return s, Bs, gms, selis


def fig_stability(horizon=6000):
    cache = os.path.join(FIG, "s17_amp.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        amps = {k: d[k] for k in d.files}
    else:
        amps = {}
        s, Bs, gms, selis = _build_models(17, 200)
        for tag, pred in (("det200", "mean"), ("stoch200", "sample")):
            f = (lambda src, b, g, r: float(G.gmm_predict_mean(src, g, b)[0])) \
                if pred == "mean" else \
                (lambda src, b, g, r: float(G.gmm_predict(src, g, b, r)[0]))
            rp = G.freerun(s, Bs, gms, selis, f, np.random.default_rng(1),
                           freerun_length=horizon)
            nc = len(np.arange(0, s["data"].shape[0], G.TS))
            amps[tag] = np.nanmax(np.abs(rp[nc:, 1:]), axis=1)
        s, Bs, gms, selis = _build_models(17, 400)
        for tag, pred in (("det400", "mean"), ("stoch400", "sample")):
            f = (lambda src, b, g, r: float(G.gmm_predict_mean(src, g, b)[0])) \
                if pred == "mean" else \
                (lambda src, b, g, r: float(G.gmm_predict(src, g, b, r)[0]))
            rp = G.freerun(s, Bs, gms, selis, f, np.random.default_rng(1),
                           freerun_length=horizon)
            nc = len(np.arange(0, s["data"].shape[0], G.TS))
            amps[tag] = np.nanmax(np.abs(rp[nc:, 1:]), axis=1)
        np.savez(cache, **amps)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for tag, c, ls in (("det200", "#1f77b4", "-"), ("stoch200", "#9ecae1", "--"),
                       ("det400", "#d62728", "-"), ("stoch400", "#fcae91", "--")):
        ax.semilogy(np.arange(len(amps[tag])) + 1, amps[tag], ls, color=c,
                    lw=1.8, label=tag)
    ax.axvline(196, color=C_MUTED, ls=":", lw=1)
    ax.annotate("leaves ±3 band\nat step 196", (196, 30), fontsize=8,
                xytext=(240, 2000), arrowprops=dict(arrowstyle="->", lw=.8))
    ax.set_xlabel("lattice step")
    ax.set_ylabel("max |y| over targets (log)")
    ax.set_title("sample 17: the 200-row model diverges without any sampling noise",
                 fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    return _save(fig, "fig3_stability.png")


# --------------------------------------------------------------------------
def _unpack(g):
    a = g
    while isinstance(a, np.ndarray):
        a = a.ravel()[0]
    return a


def fig_modes():
    import scipy.io as sio
    ship = sio.loadmat(
        f"{G.WORK}/simulation_results/indirect_k30_tau10_K3_kGMM2/"
        "sample1_freerun1_savedata.mat")
    Bs = [np.asarray(b, float) for b in ship["Bcell"].ravel()]
    gms = []
    for g in ship["gmcell"].ravel():
        d = _unpack(g)
        gms.append(dict(mu=np.asarray(d["mu"], float),
                        Sigma=np.moveaxis(np.asarray(d["Sigma"], float), 2, 0),
                        prop=np.asarray(d["ComponentProportion"], float).ravel()))
    selis = [np.asarray(x, float).ravel().astype(int) for x in ship["selicell"].ravel()]
    rp = ship["real_predict"]
    nc = 1200
    sim = rp[nc:, 1:]
    d = np.abs(np.diff(sim, axis=0))
    jump = d.max(0) / (np.median(d, axis=0) + 1e-12)
    order = np.argsort(jump)

    grid = np.linspace(-3.2, 3.2, 161)
    picks = [int(order[-1]), int(order[len(order) // 2])]
    dens = {}
    for t in picks:
        sel = selis[t]
        D = np.empty((601, grid.size))
        for ti in range(1, 602):
            first = nc + ti - 1 - 2 * (G.W - 1)
            last = nc + ti - 1
            rows = np.arange(first, last + 1, 2) - 1
            src = rp[rows][:, sel].T.ravel().reshape(1, -1)
            mu_y, var_y, w = G.conditional_gmm(gms[t], (src @ Bs[t])[0])
            D[ti - 1] = sum(wk * np.exp(-(grid - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
                            for wk, m, v in zip(w, mu_y, np.maximum(var_y, 1e-8)))
        dens[t] = D

    fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    for k, t in enumerate(picks):
        D = dens[t].T            # (y, t)
        im = ax[k].imshow(D, aspect="auto", origin="lower", cmap="magma",
                          extent=(0, 601, grid[0], grid[-1]),
                          vmin=0, vmax=np.quantile(D, .995))
        ax[k].plot(np.arange(601) + .5, sim[:, t], color="#7fdbff", lw=.9)
        ax[k].set_ylabel("y")
        ax[k].set_title(f"target {t}: jump ratio {jump[t]:.1f} per frame, "
                        f"conditional density p(y|z_t) and the sampled trajectory",
                        fontsize=9)
    ax[1].set_xlabel("lattice step after the free-run starts")
    fig.colorbar(im, ax=ax, fraction=.02, pad=.01)
    fig.suptitle("the sampler hops between two conditional modes "
                 "(bright = probable, cyan = what was actually sampled)", fontsize=10)
    return _save(fig, "fig4_modes.png")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("fam", "all"):
        fig_family()
    if cmd in ("rows", "all"):
        fig_rows()
    if cmd in ("stab", "all"):
        fig_stability()
    if cmd in ("modes", "all"):
        fig_modes()
