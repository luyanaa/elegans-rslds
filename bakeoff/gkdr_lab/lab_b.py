"""B: refit the gKDR-GMM arm with more rows on every sample, free-run, and
score with the same TDE-RICA metric suite used for the shipped bakeoff.

Writes, per sample:
  <out>/sampleN_freerun1_savedata.mat   (shipped-compatible fields)
  <out>/sampleN_models.npz              (B, gm, seli)
  <out>/sampleN_metrics.json            (real_vs_ours)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/Users/yanlu/Library/CloudStorage/"
                   "GoogleDrive-arkw.hideki@gmail.com/マイドライブ/TDE-RICA")

import gkdr as G
import kdr as K
import compare_tderica as CT


def fit_sample(sid, rows, seed=1):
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
        B, R, trace, Kx, r = K.kernel_deriv_chol(Xtr, ytr, 3, sgx, sgy, G.EPS)
        gm = G.gmm_fit(np.column_stack([Xtr @ B, ytr]))
        Bs.append(B)
        gms.append(gm)
        selis.append(sel)
    rr = np.random.default_rng(seed)
    rp = G.freerun(s, Bs, gms, selis,
                   lambda src, b, g, r: float(G.gmm_predict(src, g, b, r)[0]), rr)
    return s, rp, Bs, gms, selis


def save_savedata(path, s, rp, selis):
    nframes = s["data"].shape[0]
    tc_real = np.arange(0, nframes, 5) + 1
    tc_all = np.arange(0, nframes + 3001, 5) + 1
    targetcellnames = np.empty((len(s["names"]), 1), dtype=object)
    for i, nm in enumerate(s["names"]):
        targetcellnames[i, 0] = nm
    selicell = np.empty((1, len(selis)), dtype=object)
    for i, sel in enumerate(selis):
        selicell[0, i] = (sel + 1).reshape(-1, 1).astype(float)
    sio.savemat(path, dict(
        uniqNames=targetcellnames, targetcells=s["targetcells"].reshape(-1, 1),
        selicell=selicell, saltdata=G.salt_vector(nframes + 3001, s["sid"]).reshape(1, -1),
        targetcellnames=targetcellnames, Tc_real=tc_real.reshape(1, -1),
        Tc_all=tc_all.reshape(1, -1), real_predict=rp,
        outperm=np.arange(1, len(s["names"]) + 1).reshape(1, -1),
        train_span=np.array([[1, nframes]], float)))


def score(mat_path):
    real, sim, names, tc_real, tc_all = CT.load_gkdr_sim(mat_path)
    coeff = sio.loadmat(CT.BAKEOFF_MAT,
                        variable_names=["strNamesOrdered", "coeffEmbed2"])
    mapped_idx, coeff_g, cell_subset, missing = CT.project_to_components(
        names, coeff)
    cr = CT.project_data(real[:, cell_subset], coeff_g)
    cs = CT.project_data(sim[:, cell_subset], coeff_g)
    rep = CT.safe_similarity_report(cr, cs)
    return dict(n_cells_mapped=int(len(mapped_idx)),
                cells_missing=missing,
                real_frames=int(len(real)),
                sim_frames=int(len(sim)),
                time_alignment={k: v for k, v in rep["time_alignment"].items()},
                distribution={k: v for k, v in rep["distribution"].items()},
                dynamics={k: v for k, v in rep["dynamics"].items()},
                bakeoff_extras=CT.bakeoff_extras(cr, cs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="1:24")
    ap.add_argument("--rows", type=int, default=0, help="0 = all rows")
    ap.add_argument("--out", default="/tmp/lab_b")
    ap.add_argument("--no-metrics", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.samples.split(":"))
    os.makedirs(a.out, exist_ok=True)
    for sid in range(lo, hi + 1):
        t0 = time.time()
        s, rp, Bs, gms, selis = fit_sample(sid, a.rows)
        mat = os.path.join(a.out, f"sample{sid}_freerun1_savedata.mat")
        save_savedata(mat, s, rp, selis)
        met = None
        if not a.no_metrics:
            met = score(mat)
            with open(os.path.join(a.out, f"sample{sid}_metrics.json"), "w") as f:
                json.dump(met, f, indent=1, default=str)
        m = G.freerun_metrics(rp, s)
        with open(os.path.join(a.out, f"sample{sid}_quick.json"), "w") as f:
            json.dump(m, f, indent=1)
        print(f"sample {sid}: {time.time()-t0:.0f}s std={m['std_ratio']:.3f} "
              f"lag1={m['lag1']:.3f} jump={m['jump_ratio']:.1f}", flush=True)
        if met:
            ta = met["time_alignment"]
            print(f"   frechet={ta['frechet_distance']:.3f} "
                  f"dtw={ta['dtw_distance']:.2f} "
                  f"w1={met['distribution']['wasserstein_global']:.3f} "
                  f"kt={met['dynamics']['kernel_transition']:.3f}", flush=True)


if __name__ == "__main__":
    main()
