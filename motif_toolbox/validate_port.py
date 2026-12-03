"""Validate the numpy port against the shipped sample-1 model (K=3)."""
import numpy as np

from . import gkdr as G

def main(argv=None):
    sid = 1
    s = G.load_sample(sid)
    lags, Y, idx = G.design(s)
    keep = G.subsample_rows(len(idx), G.MAX_ROWS)
    print("rows", len(idx), "keep", len(keep))

    ship = G.sio.loadmat(
        f"{G.WORK}/simulation_results/indirect_k30_tau10_K3_kGMM2/sample{sid}_freerun1_savedata.mat")
    Bs = [np.asarray(b, float) for b in ship["Bcell"].ravel()]
    gmcell = ship["gmcell"].ravel()
    selis = [np.asarray(x, float).ravel().astype(int) for x in ship["selicell"].ravel()]

    # reconstruct gm dicts
    def unpack(g):
        a = g
        while isinstance(a, np.ndarray):
            a = a.ravel()[0]
        return a

    gms = []
    for g in gmcell:
        d = unpack(g)
        gms.append(dict(mu=np.asarray(d["mu"], float),
                        Sigma=np.moveaxis(np.asarray(d["Sigma"], float), 2, 0),
                        prop=np.asarray(d["ComponentProportion"], float).ravel()))

    r2_mean, r2_ship, ns = [], [], []
    for t in range(len(Bs)):
        sel = selis[t]
        Xf = lags[:, sel, :].reshape(len(idx), -1)
        Xk = Xf[keep]
        y = Y[keep, t]
        Xo = Xf[np.setdiff1d(np.arange(len(idx)), keep)]
        yo = Y[np.setdiff1d(np.arange(len(idx)), keep), t]
        pm = G.gmm_predict_mean(Xo, gms[t], Bs[t])
        r2_mean.append(1 - ((yo - pm) ** 2).sum() / ((yo - yo.mean()) ** 2).sum())
        # in-sample on the 200 rows
        p_in = G.gmm_predict_mean(Xk, gms[t], Bs[t])
        r2_ship.append(1 - ((y - p_in) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        ns.append(sel.size)

    r2_mean = np.array(r2_mean)
    r2_ship = np.array(r2_ship)
    print(f"one-step R2 (held-out rows)  median={np.median(r2_mean):.3f} q10={np.quantile(r2_mean,.1):.3f}")
    print(f"one-step R2 (in-sample 200)  median={np.median(r2_ship):.3f}")
    print("sources per target: min/med/max", min(ns), int(np.median(ns)), max(ns))

    rng = np.random.default_rng(1)
    rp = G.freerun(s, Bs, gms, selis,
                   lambda src, b, g, r: float(G.gmm_predict(src, g, b, r)[0]), rng)
    m = G.freerun_metrics(rp, s)
    print("freerun metrics", {k: round(v, 4) for k, v in m.items()})
    np.savez("/tmp/portval.npz", r2=r2_mean, r2_in=r2_ship, rp=rp)


if __name__ == "__main__":
    main()
