"""rSLDS free-running simulation on cleandata_smoothened2 (sample space).

Generalizes bakeoff.py's make_rslsd_lite (K-state switching linear
dynamics + joint noise, kmeans init, stickiness transitions, spectral
radius cap, variance calibration) from the 14-D occurrence space to the
raw cell space used by the gKDR-GMM baseline.

Protocol (mirrors gKDR_GMM_freerun):
  * training matrix: the same lattice (time_step=5) target-cell data the
    gKDR-GMM model saw, i.e. data(Tc_real, targetcells) from
    common_data/sample<N>_data.mat
  * free-run: 2000 lattice frames of continuation from the last 30 real
    lattice frames, 1 rollout, rng seed 0 (like bakeoff)

Output: <out>.npz with keys
  sim        (2000, Mt)  generated continuation (lattice)
  real_lat   (1200, Mt)  real lattice data the model was trained on
  names      (Mt,)       target cell names
  params     dict        K, freerun_length, seed
"""
import argparse
import json
import os
import numpy as np
import scipy.io

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import paths

CONTEXT = 30


def fit_rslsd_lite(W, K=6):
    """Switching linear dynamics, identical algorithm to bakeoff.py
    make_rslsd_lite but with D = number of columns of W."""
    D = W.shape[1]
    sc = StandardScaler().fit(W)
    Ws = sc.transform(W)
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(Ws[:-1])
    z = km.labels_
    X, Y = W[:-1], W[1:]
    A = []
    Cov = []
    for k in range(K):
        sel = z == k
        if sel.sum() < 20:
            A.append(np.eye(D) * 0.9)
            Cov.append(np.eye(D) * 0.1)
            continue
        Xs = X[sel]
        Ys = Y[sel]
        Cxx = Xs.T @ Xs + 1e-3 * np.eye(D)
        Ak = np.linalg.solve(Cxx, Xs.T @ Ys).T
        rho = max(np.abs(np.linalg.eigvals(Ak)), default=0.0)
        if rho > 0.95:
            Ak = Ak * (0.95 / rho)
        A.append(Ak)
        res = Ys - Xs @ Ak.T
        Cov.append(np.cov(res.T) + 1e-4 * np.eye(D))
    Tmat = np.zeros((K, K))
    for k in range(K):
        sel = z[:-1] == k
        nxt = z[1:][sel]
        if len(nxt):
            for k2 in range(K):
                Tmat[k, k2] = (nxt == k2).mean()
    Tmat = Tmat + 20 * np.eye(K)
    Tmat /= Tmat.sum(1, keepdims=True)

    def generate(context, length, n_roll, rng):
        all_r = []
        for _ in range(n_roll):
            cur = context[-1].copy()
            state = km.predict(sc.transform(cur[None]))[0]
            traj = [context[-CONTEXT:].copy()]
            for _ in range(length):
                state = rng.choice(K, p=Tmat[state])
                cur = A[state] @ cur + rng.multivariate_normal(
                    np.zeros(D), Cov[state])
                traj.append(cur[None])
            all_r.append(np.vstack(traj))
        return np.vstack(all_r)

    return generate, Cov


def calibrate_variance(gen, Wreal, cov_list, n_steps=700, rounds=2, seed=7):
    """Same as bakeoff.py calibrate_variance."""
    ctx = Wreal[:CONTEXT]
    real_std = Wreal.std(0).mean()
    for _ in range(rounds):
        rng = np.random.default_rng(seed)
        traj = gen(ctx, n_steps, 1, rng)
        G = traj[150:]
        cur = G.std(0).mean()
        if cur < 1e-9:
            break
        factor = (real_std / cur) ** 2
        for c in cov_list:
            c *= factor


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--common-data",
                    default=str(paths.gkdr_work() / "common_data" / "sample1_data.mat"))
    ap.add_argument("--data-csv",
                    default=str(paths.clean_dir() / "1_ratio.csv"))
    ap.add_argument("--time-step", type=int, default=5)
    ap.add_argument("--freerun-length", type=int, default=2000)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--out",
                    default=str(paths.results_dir("bakeoff") / "rslsd_freerun_sample1_K6.npz"))
    args = ap.parse_args(argv)

    d = scipy.io.loadmat(args.common_data)
    data = d["data"]
    targetcells = d["targetcells"].ravel().astype(int) - 1  # MATLAB 1-based
    targetcellnames = [str(x[0]) for x in d["targetcellnames"].ravel()]
    Tc_real = np.arange(0, data.shape[0], args.time_step)
    real_lat = data[Tc_real][:, targetcells]            # (1200, Mt) lattice
    Mt = len(targetcells)
    print(f"sample: {data.shape[0]} frames, Mt={Mt} targets, "
          f"lattice={real_lat.shape}")

    gen, Cov = fit_rslsd_lite(real_lat, K=args.K)
    calibrate_variance(gen, real_lat, Cov)

    rng = np.random.default_rng(0)
    ctx = real_lat[-CONTEXT:]
    sim = gen(ctx, args.freerun_length, 1, rng)
    sim = sim[CONTEXT:]                                  # drop context prefix
    print(f"sim {sim.shape}  real_lat std mean {real_lat.std(0).mean():.3f}  "
          f"sim std mean {sim.std(0).mean():.3f}")

    params = dict(K=args.K, freerun_length=args.freerun_length,
                  context=CONTEXT, seed=0, lattice_step=args.time_step)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, sim=sim, real_lat=real_lat,
                        names=np.array(targetcellnames),
                        params=np.array(json.dumps(params), dtype=object))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
