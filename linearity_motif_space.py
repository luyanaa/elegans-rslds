"""Decisive experiment: how linear are the dynamics in TDE-RICA motif space?

Roadmap item 0: all prior nonlinearity evidence (thesis Ch. 2) was measured
on cell-space maps.  If dynamics expressed in the shared TDE-RICA occurrence
coordinates are more linear, LDS/rSLDS linear transitions on the occurrence
space are well-founded.

Two conditions, mirroring thesis Ch. 2 tables:
  - "modeling"  (random 80/20 split): patterns recur across cycles; this is
    where kernel >> linear was shown at cell level -> the coordinate-
    linearity comparison has signal here.
  - "predicting" (time 80/20 split): unseen future; thesis found R2<0 for
    everyone at cell level -> tests the predictability frontier.

Tasks (window = 60 lattice frames = 300 real frames, motifs timeScaleG=5):
  A cell space : next lattice frame from flattened raw window  (60N feats)
  B motif space: same target from the window's 14-D occurrence W_k
  C W-dynamics : W_{k+1} from W_k (lag-1; diagnostic - overlap dominated)
Baselines: repeat-last (naive) reported everywhere.
Metrics: per-cell R2 (vs test mean) and Pearson r (shift-robust).
Linearity index LI = R2_lin / R2_rbf in each space.

Outputs: console, results/linearity_results.json, results/linearity.png
"""

import json
import time
import numpy as np
import scipy.io
from pathlib import Path

from sklearn.linear_model import RidgeCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

MAT = ("/Users/yanlu/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com/"
       "マイドライブ/test20220308_tderica_expansion_visualize_results_2_"
       "captured_comp_and_coeff.mat")
OUT = Path("/Users/yanlu/Documents/elegans/results")
OUT.mkdir(exist_ok=True)

STEP = 5
L = 60
NUM_COMP = 14


def delayembed(X, dim):
    T, N = X.shape
    out = np.empty((T - dim + 1, dim, N))
    for p in range(dim):
        out[:, p, :] = X[p:T - dim + 1 + p]
    return out


def project(tcrs_embed, coeff):
    T, d, N = tcrs_embed.shape
    X = tcrs_embed.reshape(T, d * N)
    W, *_ = np.linalg.lstsq(coeff.reshape(NUM_COMP, d * N).T, X.T, rcond=None)
    return W.T


def fit_predict_linear(Xtr, Ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(sc.transform(Xtr), Ytr)
    return m.predict(sc.transform(Xte))


def fit_predict_kernel(Xtr, Ytr, Xte, val_frac=0.2, seed=0):
    n = len(Xtr)
    nv = max(5, int(val_frac * n))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    Xf, Yf = Xtr[idx[:-nv]], Ytr[idx[:-nv]]
    Xv, Yv = Xtr[idx[-nv:]], Ytr[idx[-nv:]]
    gamma_scale = 1.0 / Xf.shape[1]
    best = None
    for g in gamma_scale * np.array([0.25, 0.5, 1.0, 2.0, 4.0]):
        for a in (0.01, 0.1, 1.0, 10.0):
            m = KernelRidge(kernel="rbf", gamma=g, alpha=a).fit(Xf, Yf)
            s = r2_score(Yv, m.predict(Xv), multioutput="raw_values").mean()
            if best is None or s > best[0]:
                best = (s, g, a)
    m = KernelRidge(kernel="rbf", gamma=best[1], alpha=best[2]).fit(Xtr, Ytr)
    return m.predict(Xte)


def pearson(y_true, y_pred):
    yt = y_true - y_true.mean(0)
    yp = y_pred - y_pred.mean(0)
    return (yt * yp).sum(0) / np.sqrt((yt ** 2).sum(0) * (yp ** 2).sum(0) + 1e-12)


def run_animal(Xl, Msub, name, seed=0):
    T, N = Xl.shape
    E = delayembed(Xl, L)                          # (T_emb, L, N)
    n = T - L                                      # samples (windows 0..n-1)
    Xwin = E[:n].reshape(n, L * N)                 # window features
    W = project(E, Msub)                           # (T_emb, 14)
    Wlag = W[:n]                                   # W_k
    Y = Xl[L:]                                     # next frame k+L
    Yc = W[1:n + 1]                                # W_{k+1}

    rng = np.random.default_rng(seed)
    rows = {
        "random": rng.permutation(n),
        "time": np.arange(n),
    }
    out = {}
    for split, perm in rows.items():
        ntr = int(0.8 * n)
        tr, te = perm[:ntr], perm[ntr:]
        res = {}
        # repeat-last baseline
        rl = Xwin[te][:, -N:]                       # last frame of window
        res["repeat_last"] = {
            "r2": float(r2_score(Y[te], rl, multioutput="raw_values").mean()),
            "r": float(pearson(Y[te], rl).mean()),
        }
        for tag, F in [("cells", Xwin), ("comps", Wlag)]:
            pl = fit_predict_linear(F[tr], Y[tr], F[te])
            pk = fit_predict_kernel(F[tr], Y[tr], F[te])
            res[f"{tag}_linear"] = {
                "r2": float(r2_score(Y[te], pl, multioutput="raw_values").mean()),
                "r": float(pearson(Y[te], pl).mean()),
            }
            res[f"{tag}_kernel"] = {
                "r2": float(r2_score(Y[te], pk, multioutput="raw_values").mean()),
                "r": float(pearson(Y[te], pk).mean()),
            }
        # W lag-1 dynamics, scored in W space
        pc_l = fit_predict_linear(Wlag[tr], Yc[tr], Wlag[te])
        pc_k = fit_predict_kernel(Wlag[tr], Yc[tr], Wlag[te])
        res["Wlag1_linear"] = {"r2": float(r2_score(Yc[te], pc_l, multioutput="raw_values").mean())}
        res["Wlag1_kernel"] = {"r2": float(r2_score(Yc[te], pc_k, multioutput="raw_values").mean())}
        li = lambda a, b: a / b if b > 1e-9 else np.nan
        res["LI_cells"] = li(res["cells_linear"]["r2"], res["cells_kernel"]["r2"])
        res["LI_comps"] = li(res["comps_linear"]["r2"], res["comps_kernel"]["r2"])
        out[split] = res
    return {"animal": name, "N": int(N), "n": int(n), "splits": out}


def main():
    t0 = time.time()
    d = scipy.io.loadmat(MAT, variable_names=["idxAnimal", "tcrsN3", "coeffEmbed2"])
    idx = d["idxAnimal"].ravel()
    tcrs = d["tcrsN3"]
    Mg = d["coeffEmbed2"][:, ::STEP, :]

    animals = np.argsort(idx)[:8]
    results = []
    for a in animals:
        Xa = tcrs[:, :, a]
        cells = np.where(np.all(np.isfinite(Xa), axis=0))[0]
        if cells.size < 10:
            continue
        Xlat = Xa[::STEP][:, cells]
        Msub = Mg[:, :, cells]
        ntr = int(0.8 * len(Xlat))
        mu, sd = Xlat[:ntr].mean(0, keepdims=True), Xlat[:ntr].std(0, keepdims=True) + 1e-9
        res = run_animal((Xlat - mu) / sd, Msub, f"animal{int(idx[a])}")
        results.append(res)

    agg = {"random": {}, "time": {}}
    for split in ("random", "time"):
        keys = ["repeat_last", "cells_linear", "cells_kernel", "comps_linear",
                "comps_kernel", "Wlag1_linear", "Wlag1_kernel"]
        for k in keys:
            agg[split][k] = float(np.nanmean([r["splits"][split][k]["r2"] for r in results]))
            if k.startswith("Wlag1"):
                continue
            agg[split][k + "_r"] = float(np.nanmean([r["splits"][split][k]["r"] for r in results]))
        agg[split]["LI_cells"] = agg[split]["cells_linear"] / agg[split]["cells_kernel"]
        agg[split]["LI_comps"] = agg[split]["comps_linear"] / agg[split]["comps_kernel"]

    for split in ("random", "time"):
        g = agg[split]
        print(f"\n===== {split} split (mean over {len(results)} animals) =====")
        print(f"  repeat-last     R2={g['repeat_last']:+.4f}  r={g['repeat_last_r']:+.3f}")
        print(f"  cells linear    R2={g['cells_linear']:+.4f}  r={g['cells_linear_r']:+.3f}")
        print(f"  cells kernel    R2={g['cells_kernel']:+.4f}  r={g['cells_kernel_r']:+.3f}")
        print(f"  comps linear    R2={g['comps_linear']:+.4f}  r={g['comps_linear_r']:+.3f}")
        print(f"  comps kernel    R2={g['comps_kernel']:+.4f}  r={g['comps_kernel_r']:+.3f}")
        print(f"  linearity index   cells={g['LI_cells']:.3f}  comps={g['LI_comps']:.3f}")
        print(f"  W lag-1 (W space): lin={g['Wlag1_linear']:.4f}  rbf={g['Wlag1_kernel']:.4f}")

    (OUT / "linearity_results.json").write_text(
        json.dumps({"aggregate": agg, "animals": results, "protocol": {
            "lattice_step": STEP, "window": L, "target": "next lattice frame",
            "motifs": "coeffEmbed2 timeScaleG=5"}}, indent=2))
    print(f"\nwrote {OUT / 'linearity_results.json'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
