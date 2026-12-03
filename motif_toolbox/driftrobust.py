"""F3: drift-robust scoring for the time split.

Time-split R2 vs the global test mean is dominated by slow drift/cycles.
Here predictions are scored with R2 computed after removing the per-cell
mean of each fixed-length chunk (absorb drift at several chunk scales).
Conditions: repeat-last, cells-linear, W14-linear, W14-kmeans-state-ridge.
"""
import argparse
import json
import numpy as np
import scipy.io
from pathlib import Path

from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score

from . import paths
from .datasets import delayembed, project

MAT = paths.motif_mat()
OUT = paths.results_dir("mainline1")
STEP, L, NUM_COMP = 5, 60, 14


def chunk_demean_r2(Yt, Yp, P):
    n = Yt.shape[0]
    Ytc, Ypc = Yt.copy(), Yp.copy()
    for s in range(0, n, P):
        e = min(s + P, n)
        mu = Yt[s:e].mean(0, keepdims=True)
        Ytc[s:e] -= mu
        Ypc[s:e] -= mu
    return float(1 - ((Ytc - Ypc) ** 2).sum() / ((Ytc) ** 2).sum())


def run(mat, out_dir):
    d = scipy.io.loadmat(mat, variable_names=["idxAnimal", "tcrsN3", "coeffEmbed2"])
    idx = d["idxAnimal"].ravel()
    Mg = d["coeffEmbed2"][:, ::STEP, :]
    out = {}
    for a in np.argsort(idx)[:8]:
        Xa = d["tcrsN3"][:, :, a]
        cells = np.where(np.all(np.isfinite(Xa), axis=0))[0]
        if cells.size < 10:
            continue
        Xl = Xa[::STEP][:, cells]
        ntr = int(0.8 * len(Xl))
        mu, sd = Xl[:ntr].mean(0, keepdims=True), Xl[:ntr].std(0, keepdims=True) + 1e-9
        Xl = (Xl - mu) / sd
        E = delayembed(Xl, L)
        n = len(Xl) - L
        Xwin = E[:n].reshape(n, L * cells.size)
        W = project(E, Mg[:, :, cells])[:n]
        Y = Xl[L:]
        tr, te = slice(0, ntr - L + 1), slice(ntr - L + 1, n)
        Yte = Y[te]

        sc = StandardScaler().fit(Xwin[tr])
        pc = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(sc.transform(Xwin[tr]), Y[tr])
        p_cells = pc.predict(sc.transform(Xwin[te]))
        scw = StandardScaler().fit(W[tr])
        pw = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(scw.transform(W[tr]), Y[tr])
        p_w = pw.predict(scw.transform(W[te]))
        # k-means state ridge (fit on train)
        km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(scw.transform(W[tr]))
        st_te = km.predict(scw.transform(W[te]))
        p_km = np.zeros_like(Yte)
        for s in range(6):
            te_sel = st_te == s
            if not te_sel.any():
                continue
            sel = km.labels_ == s
            if sel.sum() < 40:
                p_km[te_sel] = p_w[te_sel]
            else:
                m = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(
                    scw.transform(W[tr])[sel], Y[tr][sel])
                p_km[te_sel] = m.predict(scw.transform(W[te])[te_sel])
        rl = Xwin[te][:, -cells.size:]

        rows = {}
        for tag, pred in [("repeat_last", rl), ("cells_linear", p_cells),
                          ("W14_linear", p_w), ("W14_kmeans_ridge", p_km)]:
            rows[tag] = {
                "r2_global": float(r2_score(Yte, pred, multioutput="raw_values").mean()),
                "r2_chunk150": chunk_demean_r2(Yte, pred, 150),
                "r2_chunk300": chunk_demean_r2(Yte, pred, 300),
                "r": float(np.mean([np.corrcoef(Yte[:, j], pred[:, j])[0, 1]
                                    for j in range(Yte.shape[1])])),
            }
        out[f"animal{int(idx[a])}"] = rows

    agg = {k: {} for k in ["repeat_last", "cells_linear", "W14_linear", "W14_kmeans_ridge"]}
    for tag in agg:
        for metric in ["r2_global", "r2_chunk150", "r2_chunk300", "r"]:
            agg[tag][metric] = float(np.mean([out[an][tag][metric] for an in out]))
    print("=== time split, drift-robust scoring (mean over animals) ===")
    print(f"{'predictor':18s} {'R2_global':>10s} {'R2_ch150':>9s} {'R2_ch300':>9s} {'r':>6s}")
    for tag, v in agg.items():
        print(f"{tag:18s} {v['r2_global']:10.3f} {v['r2_chunk150']:9.3f} "
              f"{v['r2_chunk300']:9.3f} {v['r']:6.3f}")
    (out_dir / "timesplit_driftrobust.json").write_text(json.dumps({"aggregate": agg, "animals": out}, indent=2))
    print(f"\nwrote {out_dir / 'timesplit_driftrobust.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="F3: drift-robust scoring for the time split.")
    ap.add_argument("--mat", default=MAT, help="TDE-RICA motif .mat")
    ap.add_argument("--out-dir", default=OUT, type=Path,
                    help="default: results/mainline1 (ELEGANS_RESULTS)")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.mat, args.out_dir)


if __name__ == "__main__":
    main()
