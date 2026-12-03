"""Deterministic (conditional-mean) vs stochastic free run, long horizon.

The shipped predictor samples the conditional mixture every step.  Replacing
that sample by E[y|x] removes the noise floor, so any instability of the
fitted map shows up as a blow-up.  We report where (if anywhere) the
trajectory leaves a 20-sigma band, and the same run with the shipped
bounded sampling for reference.
"""
import json

import numpy as np

from . import gkdr as G
from . import kdr as K


def build(sid, rows):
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
        gm = G.gmm_fit(np.column_stack([Xtr @ B, ytr]))
        Bs.append(B)
        gms.append(gm)
        selis.append(sel)
    return s, Bs, gms, selis


def run(rows, horizon=6000, sid=1, seed=1):
    s, Bs, gms, selis = build(sid, rows)
    out = {}
    det = G.freerun(s, Bs, gms, selis,
                    lambda src, b, g, r: float(G.gmm_predict_mean(src, g, b)[0]),
                    np.random.default_rng(seed), freerun_length=horizon)
    nc = det.shape[0] - horizon // G.TS
    sim = det[nc:, 1:]
    amp = np.abs(sim).max(1)
    bad = np.flatnonzero(amp > 20)
    out["det_divergence_step"] = int(bad[0]) if bad.size else -1
    out["det_final_absmax"] = float(amp[-1])
    out["det_final_std"] = float(np.nanstd(sim[-1]))
    st = G.freerun(s, Bs, gms, selis,
                   lambda src, b, g, r: float(G.gmm_predict(src, g, b, r)[0]),
                   np.random.default_rng(seed), freerun_length=horizon)
    sim2 = st[nc:, 1:]
    out["stoch_final_absmax"] = float(np.abs(sim2).max())
    out["stoch_final_std"] = float(np.nanstd(sim2[-1]))
    out["det_amp_at60"] = float(np.nanstd(sim[60])) if len(sim) > 60 else None
    out["det_amp_at200"] = float(np.nanstd(sim[200])) if len(sim) > 200 else None
    out["det_amp_at600"] = float(np.nanstd(sim[600])) if len(sim) > 600 else None
    return out


def main(argv=None):
    res = {}
    for rows in (200, 400, 0):
        res[str(rows)] = run(rows)
        print(rows, json.dumps(res[str(rows)]), flush=True)
    with open("/tmp/lab_det.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
