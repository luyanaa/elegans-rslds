"""Follow-ups to linearity.py (all random 80/20 split unless noted).

F1  Piecewise linearity (rSLDS-style conditional linearity):
      - k-means states on W (K=6): per-state ridge vs global ridge
      - stimulus-phase states: phase period P estimated from the population
        mean autocorrelation; per-phase ridge vs global
      - phase-conditioned global: append sin/cos(2pi t/P) to W features
F2  Representation / readout:
      - PCA-30 on the raw window: ridge and RBF (vs 14-D RICA comps)
      - MLP readout on the 14-D comps
F3  Drift-robust scoring for the time split: R2 after per-cycle de-meaning
    (chunks of length P), for repeat-last / cells-linear / comps-linear.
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
STEP, L, NUM_COMP = 5, 60, 14
N_STATES = 6


def ridge_fit_predict(Xtr, Ytr, Xte, alphas=None):
    alphas = np.logspace(-6, 4, 21) if alphas is None else alphas
    sc = StandardScaler().fit(Xtr)
    return RidgeCV(alphas=alphas).fit(sc.transform(Xtr), Ytr).predict(sc.transform(Xte))


def rbf_fit_predict(Xtr, Ytr, Xte):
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
    return KernelRidge(kernel="rbf", gamma=best[1], alpha=best[2]).fit(Xtr, Ytr).predict(Xte)


def mean_r2(Yt, Yp):
    return float(r2_score(Yt, Yp, multioutput="raw_values").mean())


def estimate_period(m, max_lag=600, min_lag=40):
    """Dominant period of the population mean trace (train portion)."""
    m = m - m.mean()
    n = len(m)
    ac = np.array([np.corrcoef(m[:-l], m[l:])[0, 1] if l < n else 0
                   for l in range(1, max_lag + 1)])
    ac[np.isnan(ac)] = 0
    lo = slice(min_lag - 1, max_lag)
    if ac[lo].max() < 0.15:
        return None
    return int(np.argmax(ac[lo]) + min_lag)


def cycle_demean_r2(Yt, Yp, P):
    """R2 after removing per-cell mean of each P-length chunk (drift-robust)."""
    n = Yt.shape[0]
    mask = np.zeros(n, bool)
    for s in range(0, n, P):
        mask[s:min(s + P, n)] = True
    Ytc, Ypc = Yt.copy(), Yp.copy()
    # chunk means from true data (per cell)
    for s in range(0, n, P):
        e = min(s + P, n)
        mu = Yt[s:e].mean(0, keepdims=True)
        Ytc[s:e] -= mu
        Ypc[s:e] -= mu
    return float(1 - ((Ytc - Ypc) ** 2).sum() / ((Ytc) ** 2).sum())


def run_animal(Xl, Msub, name):
    T, N = Xl.shape
    E = delayembed(Xl, L)
    n = T - L
    Xwin = E[:n].reshape(n, L * N)
    W = project(E, Msub)[:n]
    Y = Xl[L:]

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    ntr = int(0.8 * n)
    tr, te = perm[:ntr], perm[ntr:]
    Ytr, Yte = Y[tr], Y[te]
    res = {"animal": name, "N": int(N), "n": int(n)}

    def add(tag, Yp, key="r2_random"):
        res.setdefault(key, {})[tag] = mean_r2(Yte, Yp)

    # ---- baselines (occurrence space) ----
    add("W14_linear", ridge_fit_predict(W[tr], Ytr, W[te]))
    add("W14_rbf", rbf_fit_predict(W[tr], Ytr, W[te]))
    add("cells_linear", ridge_fit_predict(Xwin[tr], Ytr, Xwin[te]))

    # ---- F2a: PCA-30 on raw window ----
    pca = PCA(n_components=30, random_state=0).fit(Xwin[tr])
    P30tr, P30te = pca.transform(Xwin[tr]), pca.transform(Xwin[te])
    add("PC30_linear", ridge_fit_predict(P30tr, Ytr, P30te))
    add("PC30_rbf", rbf_fit_predict(P30tr, Ytr, P30te))

    # ---- F2b: MLP readout on W ----
    scW = StandardScaler().fit(W[tr])
    mlp = MLPRegressor(hidden_layer_sizes=(48,), max_iter=600, random_state=0,
                       early_stopping=True, n_iter_no_change=20)
    mlp.fit(scW.transform(W[tr]), Ytr)
    add("W14_mlp", mlp.predict(scW.transform(W[te])))

    # ---- F1a: k-means states on W, per-state ridge ----
    Ws = scW.transform(W)                      # standardized W (fit on train)
    km = KMeans(n_clusters=N_STATES, n_init=10, random_state=0).fit(Ws[tr])
    st_tr, st_te = km.labels_, km.predict(Ws[te])
    pred = np.zeros_like(Yte)
    for s in range(N_STATES):
        sel = st_tr == s
        if sel.sum() < 40:                     # fall back to global ridge
            pred[st_te == s] = ridge_fit_predict(W[tr], Ytr, W[te])[st_te == s]
        else:
            pred[st_te == s] = ridge_fit_predict(W[tr][sel], Ytr[sel], W[te][st_te == s])
    add("W14_kmeans_state_ridge", pred)
    # dwell statistics (state persistence) on full sequence
    seq = km.predict(Ws)
    runs = np.diff(np.where(np.diff(seq) != 0)[0])
    res["state_dwell_mean"] = float(runs.mean()) if len(runs) else float("nan")
    res["state_switch_rate"] = float(len(runs)) / n

    # ---- F1b/F1c: stimulus-phase conditioning ----
    m = Xl[:ntr].mean(1)                        # population mean on train
    P = estimate_period(m)
    if P is not None and P < n:
        # phase features at the window end index (i = k+59 -> lattice 59+k)
        idx = np.arange(n) + (L - 1)
        ph = 2 * np.pi * idx / P
        Wph = np.column_stack([W, np.sin(ph), np.cos(ph)])
        add("W14_linear_phasefeat", ridge_fit_predict(Wph[tr], Ytr, Wph[te]))
        # per-phase ridge (K phase bins)
        bin_id = (idx % P) * N_STATES // P
        btr, bte = bin_id[tr], bin_id[te]
        pred = np.zeros_like(Yte)
        for s in range(N_STATES):
            sel = btr == s
            if sel.sum() < 40:
                pred[bte == s] = ridge_fit_predict(W[tr], Ytr, W[te])[bte == s]
            else:
                pred[bte == s] = ridge_fit_predict(W[tr][sel], Ytr[sel], W[te][bte == s])
        add("W14_perphase_ridge", pred)
        res["period_lattice"] = int(P)
    return res


def run(mat, out):
    t0 = time.time()
    d = scipy.io.loadmat(mat, variable_names=["idxAnimal", "tcrsN3", "coeffEmbed2"])
    idx = d["idxAnimal"].ravel()
    Mg = d["coeffEmbed2"][:, ::STEP, :]
    animals = np.argsort(idx)[:8]

    results = []
    for a in animals:
        Xa = d["tcrsN3"][:, :, a]
        cells = np.where(np.all(np.isfinite(Xa), axis=0))[0]
        if cells.size < 10:
            continue
        Xlat = Xa[::STEP][:, cells]
        ntr = int(0.8 * len(Xlat))
        mu, sd = Xlat[:ntr].mean(0, keepdims=True), Xlat[:ntr].std(0, keepdims=True) + 1e-9
        res = run_animal((Xlat - mu) / sd, Mg[:, :, cells], f"animal{int(idx[a])}")
        results.append(res)
        r = res["r2_random"]
        print(f"{res['animal']:8s} N={res['N']:3d} P={res.get('period_lattice', 'n/a')} | "
              + " ".join(f"{k}={r[k]:+.3f}" for k in
                         ["W14_linear", "W14_rbf", "PC30_linear", "W14_mlp",
                          "W14_kmeans_state_ridge", "W14_linear_phasefeat",
                          "W14_perphase_ridge"]) +
              f" | dwell={res['state_dwell_mean']:.0f}")

    keys = ["cells_linear", "W14_linear", "W14_rbf", "PC30_linear", "PC30_rbf",
            "W14_mlp", "W14_kmeans_state_ridge", "W14_linear_phasefeat",
            "W14_perphase_ridge"]
    agg = {k: float(np.mean([r["r2_random"][k] for r in results if k in r["r2_random"]]))
           for k in keys}
    print("\n=== aggregate random split ===")
    for k in keys:
        print(f"  {k:26s} R2 = {agg[k]:+.4f}")
    gain = lambda a_, b_: (a_ - b_)
    print(f"  kmeans-state over global linear: {gain(agg['W14_kmeans_state_ridge'], agg['W14_linear']):+.4f}")
    print(f"  per-phase   over global linear: {gain(agg['W14_perphase_ridge'], agg['W14_linear']):+.4f}")
    print(f"  phase-feat  over global linear: {gain(agg['W14_linear_phasefeat'], agg['W14_linear']):+.4f}")
    print(f"  PC30 over W14 (linear): {gain(agg['PC30_linear'], agg['W14_linear']):+.4f}")
    print(f"  MLP over W14 linear: {gain(agg['W14_mlp'], agg['W14_linear']):+.4f}")
    print(f"  mean dwell (frames): {np.mean([r['state_dwell_mean'] for r in results]):.0f}  "
          f"switch rate: {np.mean([r['state_switch_rate'] for r in results]):.4f}")

    (out / "followups_results.json").write_text(
        json.dumps({"aggregate_random": agg, "animals": results}, indent=2))
    print(f"\nwrote {out / 'followups_results.json'} ({time.time() - t0:.0f}s)")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="F1/F2 follow-ups: piecewise linearity, "
                    "representation/readout comparisons.")
    ap.add_argument("--mat", default=MAT, help="TDE-RICA motif .mat")
    ap.add_argument("--out-dir", default=OUT, type=Path,
                    help="default: results/mainline1 (ELEGANS_RESULTS)")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.mat, args.out_dir)


if __name__ == "__main__":
    main()
