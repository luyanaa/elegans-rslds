"""C: conditional-model family comparison at fixed (shipped) KDR features.

Features B are the shipped sample-1 K=3 matrices, so every family sees the
same 3-D regressor z = B^T x on the same 200 training rows.  Question: is the
free-run degeneracy explained by the conditional family (GMM2), or does every
family degrade the same way (=> feature/estimation bottleneck)?
"""
import numpy as np
import scipy.io as sio
from . import gkdr as G

SID = 1
rng = np.random.default_rng(7)


def unpack(g):
    a = g
    while isinstance(a, np.ndarray):
        a = a.ravel()[0]
    return a


def load_models(sid, K="3"):
    ship = sio.loadmat(
        f"{G.WORK}/simulation_results/indirect_k30_tau10_K{K}_kGMM2/"
        f"sample{sid}_freerun1_savedata.mat")
    Bs = [np.asarray(b, float) for b in ship["Bcell"].ravel()]
    gms = []
    for g in ship["gmcell"].ravel():
        d = unpack(g)
        gms.append(dict(mu=np.asarray(d["mu"], float),
                        Sigma=np.moveaxis(np.asarray(d["Sigma"], float), 2, 0),
                        prop=np.asarray(d["ComponentProportion"], float).ravel()))
    selis = [np.asarray(x, float).ravel().astype(int) for x in ship["selicell"].ravel()]
    return Bs, gms, selis, ship


# ---- families -----------------------------------------------------------
class GMM2:
    name = "GMM2"

    def __init__(self, gm, B):
        self.gm, self.B = gm, B

    def mean(self, X):
        return G.gmm_predict_mean(X, self.gm, self.B)

    def sample(self, src, r):
        return float(G.gmm_predict(src, self.gm, self.B, r)[0])


class GMM1:
    name = "GMM1"

    def __init__(self, mu, S, B):
        self.mu, self.S, self.B = mu, S, B
        d = len(mu) - 1
        self.Sxx = S[:d, :d]
        self.corr = np.linalg.solve(self.Sxx, S[-1, :d])
        self.var = max(S[-1, -1] - self.corr @ S[:d, -1], 1e-8)

    def mean(self, X):
        z = X @ self.B
        return (z - self.mu[:3]) @ self.corr + self.mu[-1]

    def sample(self, src, r):
        z = (src @ self.B)[0]
        return float(self.mu[-1] + self.corr @ (z - self.mu[:3]) + np.sqrt(self.var) * r.standard_normal())


class KNN:
    name = "kNN10"

    def __init__(self, Z, y, B, k=10):
        self.Z, self.y, self.B, self.k = Z, y, B, k
        self.resid = y - self._mean_z(Z)

    def _mean_z(self, Zq):
        out = np.empty(len(Zq))
        for i, q in enumerate(Zq):
            d = ((self.Z - q) ** 2).sum(1)
            idx = np.argpartition(d, self.k)[: self.k]
            out[i] = self.y[idx].mean()
        return out

    def mean(self, X):
        return self._mean_z(X @ self.B)

    def sample(self, src, r):
        return float(self.mean(src)[0] + r.choice(self.resid))


class Ridge:
    name = "ridge"

    def __init__(self, Z, y, B, lam=1e-2):
        self.B = B
        mu, sd = Z.mean(0), Z.std(0) + 1e-12
        A = np.column_stack([(Z - mu) / sd, np.ones(len(Z))])
        Gmat = A.T @ A + lam * len(Z) * np.diag([1, 1, 1, 0])
        self.w = np.linalg.solve(Gmat, A.T @ y)
        self.mu, self.sd = mu, sd
        resid = y - A @ self.w
        self.resid = resid

    def mean(self, X):
        Z = X @ self.B
        A = np.column_stack([(Z - self.mu) / self.sd, np.ones(len(Z))])
        return A @ self.w

    def sample(self, src, r):
        return float(self.mean(src)[0] + r.choice(self.resid))


def main(argv=None):
    s = G.load_sample(SID)
    lags, Y, idx = G.design(s)
    keep = G.subsample_rows(len(idx), G.MAX_ROWS)
    out_idx = np.setdiff1d(np.arange(len(idx)), keep)
    Bs, gms, selis, ship = load_models(SID)

    fams = {k: [] for k in ("GMM2", "GMM1", "kNN10", "ridge")}
    r2 = {k: [] for k in fams}
    fam_models = {k: [] for k in fams}
    for t in range(len(Bs)):
        sel = selis[t]
        Xf = lags[:, sel, :].reshape(len(idx), -1)
        Xk, yk = Xf[keep], Y[keep, t]
        Xo, yo = Xf[out_idx], Y[out_idx, t]
        Zk = Xk @ Bs[t]
        gm = gms[t]
        fit1 = G.gmm_fit(np.column_stack([Zk, yk]), k=1)

        models = {
            "GMM2": GMM2(gm, Bs[t]),
            "GMM1": GMM1(fit1["mu"][0], fit1["Sigma"][0], Bs[t]),
            "kNN10": KNN(Zk, yk, Bs[t], 10),
            "ridge": Ridge(Zk, yk, Bs[t]),
        }
        for n, m in models.items():
            p = m.mean(Xo)
            r2[n].append(1 - ((yo - p) ** 2).sum() / ((yo - yo.mean()) ** 2).sum())
            fam_models[n].append(m)

    print(f"{'family':8s} {'R2 med':>7s} {'R2 q10':>7s} {'std':>6s} {'lag1':>6s} {'jump':>6s} {'flat':>5s}")
    res = {}
    for n in fams:
        # one shared free-run seed per family for comparability
        rr = np.random.default_rng(11)
        rp = G.freerun(s, Bs, fam_models[n], selis,
                       lambda src, b, g, r: g.sample(src, r), rr)
        m = G.freerun_metrics(rp, s)
        r2n = np.array(r2[n])
        res[n] = dict(r2_med=float(np.median(r2n)), r2_q10=float(np.quantile(r2n, .1)), **m)
        print(f"{n:8s} {np.median(r2n):7.3f} {np.quantile(r2n,.1):7.3f} "
              f"{m['std_ratio']:6.3f} {m['lag1']:6.3f} {m['jump_ratio']:6.1f} {m['flat_cells']:5d}")

    np.savez("/tmp/lab_c.npz", **{f"r2_{k}": np.array(v) for k, v in r2.items()})
    import json
    with open("/tmp/lab_c.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
