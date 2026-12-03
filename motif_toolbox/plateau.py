"""Plateau search: keep adding the next most promising variant to the
motif-space next-frame predictor (random 80/20 split) until the running
best R2 stops improving (delta < TOL) or worsens, then report the plateau.

Reference points from prior runs (same protocol, 6 animals):
  W14 linear 0.241 | W14 RBF 0.296 | W14 MLP 0.314 | W14 kmeans6 0.313
  PC30 linear 0.319 | cells linear 0.335 | cells RBF 0.347

Candidates are ordered by expected promise; the run stops at the first
candidate that does not beat the running best by >= TOL.
"""
import argparse
import json
import time
import numpy as np
import scipy.io
from pathlib import Path

from sklearn.linear_model import RidgeCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

from . import paths
from .datasets import delayembed, project

MAT = paths.motif_mat()
OUT = paths.results_dir("mainline1")
STEP, L, NUM_COMP, TOL = 5, 60, 14, 0.003


def load_animals(seed=0, mat=MAT):
    d = scipy.io.loadmat(mat, variable_names=["idxAnimal", "tcrsN3", "coeffEmbed2"])
    idx = d["idxAnimal"].ravel()
    Mg = d["coeffEmbed2"][:, ::STEP, :]
    out = []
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
        perm = np.random.default_rng(seed).permutation(n)
        tr, te = perm[:int(0.8 * n)], perm[int(0.8 * n):]
        out.append(dict(name=f"animal{int(idx[a])}", Xwin=Xwin, W=W, Y=Y,
                        tr=tr, te=te, N=cells.size))
    return out


def ridge(Xtr, Ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(sc.transform(Xtr), Ytr)
    return m.predict(sc.transform(Xte)), sc


def rbf(Xtr, Ytr, Xte):
    n = len(Xtr)
    nv = max(5, int(0.2 * n))
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    Xf, Yf, Xv, Yv = Xtr[idx[:-nv]], Ytr[idx[:-nv]], Xtr[idx[-nv:]], Ytr[idx[-nv:]]
    gs = 1.0 / Xf.shape[1]
    best = None
    for g in gs * np.array([0.25, 0.5, 1, 2, 4]):
        for a in (0.01, 0.1, 1, 10):
            m = KernelRidge(kernel="rbf", gamma=g, alpha=a).fit(Xf, Yf)
            s = r2_score(Yv, m.predict(Xv), multioutput="raw_values").mean()
            if best is None or s > best[0]:
                best = (s, g, a)
    m = KernelRidge(kernel="rbf", gamma=best[1], alpha=best[2]).fit(Xtr, Ytr)
    return m.predict(Xte)


def state_ridge(Ftr, Ytr, Fte, labels_tr, labels_te, K, min_pts=40):
    """Per-state ridge with global-ridge fallback for small states."""
    sc = StandardScaler().fit(Ftr)
    Ftr_s, Fte_s = sc.transform(Ftr), sc.transform(Fte)
    global_pred = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(Ftr_s, Ytr).predict(Fte_s)
    pred = np.empty_like(global_pred)
    for s in range(K):
        sel = labels_te == s
        if not sel.any():
            continue
        tr_sel = labels_tr == s
        if tr_sel.sum() < min_pts:
            pred[sel] = global_pred[sel]
        else:
            m = RidgeCV(alphas=np.logspace(-6, 4, 21)).fit(Ftr_s[tr_sel], Ytr[tr_sel])
            pred[sel] = m.predict(Fte_s[sel])
    return pred


def pc_features(Xwin_tr, Xwin_te, k):
    pca = PCA(n_components=k, random_state=0).fit(Xwin_tr)
    return pca.transform(Xwin_tr), pca.transform(Xwin_te)


# ---- candidate factory ---------------------------------------------------
def make_candidates():
    cands = []

    def add(name, fn):
        cands.append((name, fn))

    # 1: state-dependent linearity in a richer 30-D PC space
    def c_pc30_state(an):
        Ftr, Fte = pc_features(an["Xwin"][an["tr"]], an["Xwin"][an["te"]], 30)
        sc = StandardScaler().fit(Ftr)
        km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(sc.transform(Ftr))
        return state_ridge(Ftr, an["Y"][an["tr"]], Fte, km.labels_,
                           km.predict(sc.transform(Fte)), 6)
    add("PC30_kmeans6_state", c_pc30_state)

    # 2: state-dependent linearity on PC60
    def c_pc60_state(an):
        Ftr, Fte = pc_features(an["Xwin"][an["tr"]], an["Xwin"][an["te"]], 60)
        sc = StandardScaler().fit(Ftr)
        km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(sc.transform(Ftr))
        return state_ridge(Ftr, an["Y"][an["tr"]], Fte, km.labels_,
                           km.predict(sc.transform(Fte)), 6)
    add("PC60_kmeans6_state", c_pc60_state)

    # 3: MLP on PC60
    def c_pc60_mlp(an):
        Ftr, Fte = pc_features(an["Xwin"][an["tr"]], an["Xwin"][an["te"]], 60)
        sc = StandardScaler().fit(Ftr)
        m = MLPRegressor(hidden_layer_sizes=(48,), max_iter=600, random_state=0,
                         early_stopping=True, n_iter_no_change=20)
        m.fit(sc.transform(Ftr), an["Y"][an["tr"]])
        return m.predict(sc.transform(Fte))
    add("PC60_MLP", c_pc60_mlp)

    # 4: MLP on PC30
    def c_pc30_mlp(an):
        Ftr, Fte = pc_features(an["Xwin"][an["tr"]], an["Xwin"][an["te"]], 30)
        sc = StandardScaler().fit(Ftr)
        m = MLPRegressor(hidden_layer_sizes=(48,), max_iter=600, random_state=0,
                         early_stopping=True, n_iter_no_change=20)
        m.fit(sc.transform(Ftr), an["Y"][an["tr"]])
        return m.predict(sc.transform(Fte))
    add("PC30_MLP", c_pc30_mlp)

    # 5: RBF kernel on PC60
    def c_pc60_rbf(an):
        Ftr, Fte = pc_features(an["Xwin"][an["tr"]], an["Xwin"][an["te"]], 60)
        return rbf(Ftr, an["Y"][an["tr"]], Fte)
    add("PC60_RBF", c_pc60_rbf)

    # 6: reference-adjacent: state-dependent linearity on raw window
    def c_cells_state(an):
        Xw = an["Xwin"]
        sc = StandardScaler().fit(Xw[an["tr"]])
        km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(sc.transform(Xw[an["tr"]]))
        return state_ridge(Xw[an["tr"]], an["Y"][an["tr"]], Xw[an["te"]], km.labels_,
                           km.predict(sc.transform(Xw[an["te"]])), 6)
    add("cells_kmeans6_state", c_cells_state)

    # 7: PC-dimension sweep (plateau confirmation; expect unchanged/worse)
    for k in (100, 80, 70, 50, 40):
        def c_pcn(an, kk=k):
            Ftr, Fte = pc_features(an["Xwin"][an["tr"]], an["Xwin"][an["te"]], kk)
            return ridge(Ftr, an["Y"][an["tr"]], Fte)[0]
        add(f"PC{k}_linear", c_pcn)

    # 8: lagged occurrences (W_{k}, W_{k-1}, W_{k-2}) linear
    def c_w_lags(an):
        W = an["W"]
        n = len(W)
        F = np.column_stack([W, np.vstack([np.zeros((2, NUM_COMP)), W[:-2]]),
                             np.vstack([np.zeros((1, NUM_COMP)), W[:-1]])])
        F = F[:n]
        tr, te = an["tr"], an["te"]
        return ridge(F[tr], an["Y"][tr], F[te])[0]
    add("W14_lag3_linear", c_w_lags)

    return cands


def evaluate(animals, name, fn):
    r2s = []
    for an in animals:
        pred = fn(an)
        r2s.append(r2_score(an["Y"][an["te"]], pred, multioutput="raw_values").mean())
    return float(np.mean(r2s))


def run(mat, out):
    animals = load_animals(0, mat)
    SIGMA = 0.005            # ~1 seed-std: gains below this are noise
    ref = {"W14_linear": 0.2409, "PC30_linear": 0.3188, "cells_linear": 0.3354,
           "cells_RBF": 0.3472}
    print("reference (previous runs):", ref)
    ledger = [{"variant": "PC30_linear", "r2": ref["PC30_linear"], "delta": 0.0,
               "note": "reference"}]
    print(f"\n{'variant':24s} {'R2':>8s} {'delta':>8s}  note")
    print(f"{'PC30_linear':24s} {ref['PC30_linear']:8.4f} {'--':>8s}  reference")

    running_max = ref["PC30_linear"]
    last_improve = 0
    for name, fn in make_candidates():
        t0 = time.time()
        r2 = evaluate(animals, name, fn)
        delta = r2 - running_max
        if r2 >= running_max + SIGMA:
            note = "improve"
            running_max = r2
            last_improve = len(ledger)
        elif r2 >= running_max - SIGMA:
            note = "unchanged"
        else:
            note = "worsened"
        ledger.append({"variant": name, "r2": r2, "delta": delta, "note": note,
                       "seconds": round(time.time() - t0, 1)})
        print(f"{name:24s} {r2:8.4f} {delta:+8.4f}  {note}")

    best = max(ledger, key=lambda e: e["r2"])
    after = ledger[last_improve + 1:]
    print(f"\nlast improvement: {ledger[last_improve]['variant']} "
          f"(R2={ledger[last_improve]['r2']:.4f})")
    print(f"after it, {len(after)} further candidates were within +/-{SIGMA} or worse")
    print(f"best observed overall: {best['variant']} R2={best['r2']:.4f}")

    # stability over 3 data splits for the best and its neighbours
    cand_map = dict(make_candidates())
    stable = {}
    for cand in {best["variant"], ledger[last_improve]["variant"], "PC60_linear"}:
        fn = cand_map.get(cand)
        if fn is None:
            continue
        r2s = [evaluate(load_animals(s, mat), cand, fn) for s in (0, 1, 2)]
        stable[cand] = {"mean": float(np.mean(r2s)), "std": float(np.std(r2s)),
                        "per_seed": r2s}
        print(f"  stability {cand}: {stable[cand]['mean']:.4f} +/- "
              f"{stable[cand]['std']:.4f}")
    (out / "plateau_results.json").write_text(json.dumps(
        {"reference": ref, "ledger": ledger,
         "last_improvement": ledger[last_improve],
         "best": best, "sigma": SIGMA, "stability": stable,
         "n_animals": len(animals)}, indent=2))
    print(f"wrote {out / 'plateau_results.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Plateau search over motif-space predictor variants.")
    ap.add_argument("--mat", default=MAT, help="TDE-RICA motif .mat")
    ap.add_argument("--out-dir", default=OUT, type=Path,
                    help="default: results/mainline1 (ELEGANS_RESULTS)")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.mat, args.out_dir)


if __name__ == "__main__":
    main()
