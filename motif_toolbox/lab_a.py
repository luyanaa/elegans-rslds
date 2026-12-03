"""A: does the 200-row KDR subsample (not the model family) explain the
free-run degeneracy?  Same pipeline, increasing numbers of fitted rows.

Protocol (identical for every arm):
  * every 6th embedded row (191 of 1141) is a fixed holdout, excluded from
    every arm's training pool, and used for the one-step R^2,
  * training rows are a uniform subsample (round(linspace)) of the remaining
    950 rows,
  * B from KernelDeriv_chol (candx=1, eps=1e-5), gm from GMMfit(kGMM=2).
The 200-row arm additionally reproduces the shipped B exactly (asserted in
validate_port.py / lab_a output).
"""
import argparse
import json

import numpy as np
from . import gkdr as G
from . import kdr as K


def run(rows_list, targets, sid=1, seed=11):
    s = G.load_sample(sid)
    lags, Y, idx = G.design(s)
    n = len(idx)
    # fixed interleaved holdout, excluded from every arm's training pool
    test = np.arange(0, n, 6)
    pool = np.setdiff1d(np.arange(n), test)
    out = {}
    for rows in rows_list:
        tr = G.subsample_rows(len(pool), rows) if rows < len(pool) else pool
        r2, metrics = [], None
        Bs, gms, selis = [], [], []
        t0 = None
        for t in targets:
            sel = G.select_sources(s, t)
            X = lags[:, sel, :].reshape(n, -1)
            Xtr, ytr = X[tr], Y[tr, t]
            sgx = max(K.median_dist(Xtr), np.sqrt(np.finfo(float).eps))
            sgy = max(K.median_dist(ytr), np.sqrt(np.finfo(float).eps))
            B, R, trace, Kx, r = K.kernel_deriv_chol(Xtr, ytr, 3, sgx, sgy, G.EPS)
            gm = G.gmm_fit(np.column_stack([Xtr @ B, ytr]))
            p = G.gmm_predict_mean(X[test], gm, B)
            yo = Y[test, t]
            r2.append(1 - ((yo - p) ** 2).sum() / ((yo - yo.mean()) ** 2).sum())
            Bs.append(B)
            gms.append(gm)
            selis.append(sel)
        rr = np.random.default_rng(seed)
        rp = G.freerun(s, Bs, gms, selis,
                       lambda src, b, g, r: float(G.gmm_predict(src, g, b, r)[0]), rr,
                       target_idx=targets)
        metrics = G.freerun_metrics(rp, s, target_idx=targets)
        r2 = np.array(r2)
        out[rows] = dict(r2_med=float(np.median(r2)), r2_q10=float(np.quantile(r2, .1)),
                         r2_mean=float(r2.mean()), **metrics, n_targets=len(targets))
        np.save(f"/tmp/lab_a_r2_{rows}.npy", r2)
        print(f"rows={rows:5d}  R2 med={out[rows]['r2_med']:.3f} q10={out[rows]['r2_q10']:.3f}"
              f"  std={metrics['std_ratio']:.3f} lag1={metrics['lag1']:.3f}"
              f" jump={metrics['jump_ratio']:.1f} flat={metrics['flat_cells']}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="A: does the 200-row KDR subsample explain the "
                    "free-run degeneracy?")
    ap.add_argument("--rows", default="200,400,941")
    ap.add_argument("--targets", default="0:50")
    ap.add_argument("--sid", type=int, default=1)
    ap.add_argument("--out", default="/tmp/lab_a.json")
    a = ap.parse_args(argv)
    parts = a.targets.split(":")
    tg = list(range(int(parts[0]), int(parts[1])))
    res = run([int(x) for x in a.rows.split(",")], tg, a.sid)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
