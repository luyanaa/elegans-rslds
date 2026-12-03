"""Three-way bake-off: generative models in the TDE-RICA occurrence space.

Models (all generate 14-D occurrence trajectories W, conditioned on the
first CONTEXT real frames; scored vs the real W trajectory):
  deepar      - GRU Gaussian autoregressive (torch)
  diffusion   - DDPM over W segments, conditional via context substitution
                (torch), non-recursive per segment, segments chained
  magi_lite   - learned velocity field (nonparametric drift, RBF kernel)
                + joint Gaussian noise; Euler-Maruyama (numpy)
  rslsd_lite  - K-state switching linear dynamics + joint noise (numpy)

Metrics (distributional + dynamics; no time alignment assumed):
  corr matrix MSE, variance maintenance (std ratio, tail decay),
  sliced Wasserstein, mean per-component KL, kernel transition operator
  distance, per-component range overlap.

Usage:
  motif-toolbox bakeoff --mode smoke|full
                        [--data data/bakeoff_data.npz] [--animals 6]
                        [--rollouts 4] [--epochs 200] [--device auto]
"""
import argparse
import json
import os
import time
import numpy as np

from . import paths
from .metrics import metric_report

# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
STEP, L, NUM_COMP = 5, 60, 14
CONTEXT = 30          # conditioning frames (lattice)
TARGET = 96           # diffusion segment length


def load_bundle(path):
    d = np.load(path, allow_pickle=True)
    meta = d["meta"].item() if "meta" in d else {}
    animals = []
    for i in range(int(d["n_animals"])):
        animals.append(dict(
            name=str(d[f"name_{i}"]),
            W=d[f"W_{i}"],          # (T_lat, 14) occurrences
            Xlat=d[f"Xlat_{i}"],    # (T_lat, N) z-scored lattice cells
        ))
    return animals, meta


def windows(W, ctx, tgt, stride=2):
    """Overlapping (ctx+tgt)-long windows of W -> (n, ctx+tgt, D)."""
    n = len(W)
    m = ctx + tgt
    idx = np.arange(0, n - m + 1, stride)
    return np.stack([W[i:i + m] for i in idx])


# --------------------------------------------------------------------------
# DeepAR (torch)
# --------------------------------------------------------------------------
def make_deepar(Wtr, epochs, device):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self, D, hid=64, layers=2):
            super().__init__()
            self.gru = nn.GRU(D, hid, layers, batch_first=True)
            self.head = nn.Linear(hid, 2 * D)

        def forward(self, x, h=None):
            out, h = self.gru(x, h)
            p = self.head(out)
            return p, h

    D = Wtr.shape[1]
    net = Net(D).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    win = windows(Wtr, 0, 96, stride=4)
    X = torch.tensor(win, dtype=torch.float32).to(device)
    n_batch = max(1, len(X) // 64)
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for b in range(n_batch):
            xb = X[b::n_batch]
            p, _ = net(xb[:, :-1])
            mu, lv = p[..., :D], p[..., D:]
            xnext = xb[:, 1:]
            nll = 0.5 * ((xnext - mu) ** 2 / torch.exp(lv) + lv
                         + np.log(2 * np.pi))
            loss = nll.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
    net.eval()

    def generate(context, length, n_roll, rng):
        # context: (C, D)
        all_r = []
        with torch.no_grad():
            for r in range(n_roll):
                ctx = torch.tensor(context, dtype=torch.float32).to(device)
                _, h = net(ctx[None])
                out = list(context)
                for _ in range(length):
                    xi = torch.tensor(np.asarray(out[-1])[None, None],
                                      dtype=torch.float32, device=device)
                    p, h = net(xi, h)
                    mu, lv = p[0, 0, :D], p[0, 0, D:]
                    sd = torch.exp(0.5 * lv).cpu().numpy()
                    nxt = mu.cpu().numpy() + rng.standard_normal(D) * sd
                    out.append(nxt)
                all_r.append(np.array(out))
        return np.vstack(all_r)

    return generate


# --------------------------------------------------------------------------
# Diffusion (torch, DDPM + context substitution; optional rSLDS-state cond.)
# --------------------------------------------------------------------------
def make_diffusion(Wtr, epochs, device, state_model=None):
    import torch
    from torch import nn
    import torch.nn.functional as Fn

    D = Wtr.shape[1]
    LEN = CONTEXT + TARGET
    Kc = 0 if state_model is None else state_model[0].n_clusters
    IN_CH = D + Kc
    T = 100
    beta = torch.linspace(1e-4, 0.02, T, device=device)
    alpha = 1 - beta
    abar = torch.cumprod(alpha, 0)

    def block(dil):
        return nn.Sequential(
            nn.Conv1d(48, 48, 5, padding=2 * dil, dilation=dil),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.SiLU(),
        )

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tmlp = nn.Sequential(nn.Linear(1, 32), nn.SiLU(),
                                      nn.Linear(32, 96))
            self.blocks = nn.ModuleList([block(1), block(2), block(4),
                                         block(8)])
            self.gamma = nn.Linear(96, 2 * 4 * 48)
            self.inp = nn.Conv1d(IN_CH, 48, 1)
            self.out = nn.Conv1d(48, D, 1)

        def forward(self, x, t):
            # x (B, IN_CH, L); t (B,)
            te = self.tmlp(t[:, None])
            g = self.gamma(te).chunk(8, 1)
            h = self.inp(x)
            skips = []
            for bi, blk in enumerate(self.blocks):
                gs, gb = g[2 * bi], g[2 * bi + 1]
                z = blk(h)
                z = z * gs[:, :, None] + gb[:, :, None]
                skips.append(z)
                h = h + z
            h = sum(skips) / len(skips)
            return self.out(h)

    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)

    # training windows; state paths if conditioned
    m = LEN
    n = len(Wtr)
    idx = np.arange(0, n - m + 1, 2)
    win = np.stack([Wtr[i:i + m] for i in idx])          # (nw, LEN, D)
    if state_model is not None:
        km, sc, Tmat, z_all = state_model
        onehot = np.eye(Kc)[z_all]                        # (len(Wtr), Kc)
        sp = np.stack([onehot[i:i + m] for i in idx])     # (nw, LEN, Kc)
        F = np.concatenate([win, sp], axis=2)             # (nw, LEN, D+Kc)
    else:
        F = win
    X = torch.tensor(F, dtype=torch.float32).to(device)   # (nw, LEN, IN_CH)
    n_batch = max(1, len(X) // 32)
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for b in range(n_batch):
            xb = X[b::n_batch].transpose(1, 2)            # (B, IN_CH, LEN)
            B = xb.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            eps = torch.randn(B, D, LEN, device=device)
            a = abar[t][:, None, None]
            xw = xb[:, :D]
            xnoisy = torch.sqrt(a) * xw + torch.sqrt(1 - a) * eps
            xin = torch.cat([xnoisy, xb[:, D:]], dim=1)
            pred = net(xin, t.float())
            loss = Fn.mse_loss(pred, eps)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
    net.eval()

    @torch.no_grad()
    def generate(context, length, n_roll, rng):
        torch.manual_seed(int(rng.integers(1 << 30)))
        ctx = torch.tensor(context, dtype=torch.float32).to(device)
        all_r = []
        for r in range(n_roll):
            # running discrete-state path (conditioned model only)
            if state_model is not None:
                km, sc, Tmat, _ = state_model
                spath = list(km.predict(sc.transform(context[-CONTEXT:])))
            segs = [context]
            cur = context
            for _ in range((length + TARGET - 1) // TARGET):
                if len(cur) < CONTEXT:
                    pad = np.repeat(cur[[-1]], CONTEXT - len(cur), axis=0)
                    cc = np.vstack([cur, pad])
                else:
                    cc = cur[-CONTEXT:]
                full = np.zeros((LEN, D))
                full[:CONTEXT] = cc
                if state_model is not None:
                    # extend the state path: context tail + simulated forward
                    while len(spath) < CONTEXT + TARGET:
                        spath.append(int(rng.choice(Kc, p=Tmat[spath[-1]])))
                    oh = np.eye(Kc)[np.array(spath[:CONTEXT + TARGET])]
                    spath = list(spath[TARGET:])          # slide window
                else:
                    oh = np.zeros((0, 0))
                xt = torch.randn(1, D, LEN, device=device)
                ctx_t = torch.tensor(cc, dtype=torch.float32).to(device)
                for tt in range(T - 1, -1, -1):
                    tb = torch.full((1,), float(tt), device=device)
                    if state_model is not None:
                        oh_t = torch.tensor(oh[None], dtype=torch.float32,
                                            device=device).transpose(1, 2)
                        xin = torch.cat([xt, oh_t], dim=1)
                    else:
                        xin = xt
                    eps_p = net(xin, tb)
                    a_ = abar[tt]
                    if tt > 0:
                        zz = torch.randn_like(xt)
                        x0 = (xt - torch.sqrt(1 - a_) * eps_p) / torch.sqrt(a_)
                        var = (1 - abar[tt - 1]) / (1 - a_) * beta[tt]
                        xt = (torch.sqrt(alpha[tt]) * (1 - abar[tt - 1]) / (1 - a_)) * xt \
                            + (abar[tt - 1] * beta[tt] / (1 - a_)) * x0 \
                            + torch.sqrt(var.clamp(min=1e-12)) * zz
                    else:
                        xt = (xt - torch.sqrt(1 - a_) * eps_p) / torch.sqrt(a_)
                    a_ctx = abar[tt]
                    eps_ctx = torch.randn_like(ctx_t)
                    ctx_noisy = (torch.sqrt(a_ctx) * ctx_t
                                 + torch.sqrt(1 - a_ctx) * eps_ctx)
                    xt[0, :, :CONTEXT] = ctx_noisy.T
                seg = xt[0].cpu().numpy().T            # (LEN, D)
                segs.append(seg[CONTEXT:])
                cur = np.vstack([cur, seg[CONTEXT:]])
            all_r.append(np.vstack(segs))
        return np.vstack(all_r)

    return generate


def calibrate_variance(gen, Wreal, cov_list, n_steps=700, rounds=2, seed=7):
    """Scale noise covariances (in place) so rollout std matches real std."""
    ctx = Wreal[:CONTEXT]
    real_std = Wreal.std(0).mean()
    for _ in range(rounds):
        rng = np.random.default_rng(seed)
        traj = gen(ctx, n_steps, 1, rng)
        G = traj[150:]                       # drop context + burn-in
        cur = G.std(0).mean()
        if cur < 1e-9:
            break
        factor = (real_std / cur) ** 2
        for c in cov_list:
            c *= factor


def fit_state_model(Wtr, K=6):
    """rSLDS-lite discrete-state model: kmeans init + stickiness transitions.

    Returns (km, sc, Tmat, z_all) where z_all are state labels aligned to Wtr.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Wtr)
    Ws = sc.transform(Wtr)
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(Ws[:-1])
    z = km.predict(Ws)                       # labels aligned to Wtr rows
    Tmat = np.zeros((K, K))
    for k in range(K):
        sel = z[:-1] == k
        nxt = z[1:][sel]
        if len(nxt):
            for k2 in range(K):
                Tmat[k, k2] = (nxt == k2).mean()
    Tmat = Tmat + 20 * np.eye(K)             # stickiness
    Tmat /= Tmat.sum(1, keepdims=True)
    return km, sc, Tmat, z


# --------------------------------------------------------------------------
# MAGI-lite: learned velocity field (RBF drift) + joint noise (numpy)
# --------------------------------------------------------------------------
def make_magi_lite(Wtr):
    X = Wtr[:-1]
    dX = Wtr[1:] - Wtr[:-1]
    n = len(X)
    # subsample reference points for the kernel drift estimate
    if n > 500:
        sub_i = np.linspace(0, n - 1, 500).astype(int)
        Xr, dXr = X[sub_i], dX[sub_i]
    else:
        Xr, dXr = X, dX
    sub = Xr
    dd = np.linalg.norm(sub[:, None] - sub[None, :], axis=-1)
    sig = np.median(dd[dd > 0]) or 1.0
    # kernel mass at reference points (self-term included) -> low-mass threshold
    mass_ref = np.exp(-dd ** 2 / (2 * sig ** 2)).sum(1)
    med_mass = float(np.median(mass_ref))
    noise_cov = [np.cov(dX.T) + 1e-6 * np.eye(NUM_COMP)]   # mutable container

    def drift(z):
        d = np.linalg.norm(Xr - z, axis=1)
        k = np.exp(-d ** 2 / (2 * sig ** 2))
        mass = k.sum()
        v = (k @ dXr) / (mass + 1e-12)
        if mass < 0.1 * med_mass:
            # off-manifold: pull toward the nearest reference point
            v = v + 0.15 * (Xr[np.argmin(d)] - z)
        return v

    def generate(context, length, n_roll, rng):
        all_r = []
        for _ in range(n_roll):
            cur = context[-1].copy()
            traj = [context[-CONTEXT:].copy()]
            for _ in range(length):
                v = drift(cur)
                cur = cur + v + rng.multivariate_normal(
                    np.zeros(NUM_COMP), noise_cov[0])
                traj.append(cur[None])
            all_r.append(np.vstack(traj))
        return np.vstack(all_r)

    calibrate_variance(generate, Wtr, noise_cov)
    return generate


# --------------------------------------------------------------------------
# rSLDS-lite: switching linear dynamics + joint noise (numpy)
# --------------------------------------------------------------------------
def make_rslsd_lite(Wtr, K=6):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Wtr)
    Ws = sc.transform(Wtr)
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(Ws[:-1])
    z = km.labels_
    X, Y = Wtr[:-1], Wtr[1:]
    A = []
    Cov = []
    for k in range(K):
        sel = z == k
        if sel.sum() < 20:
            A.append(np.eye(NUM_COMP) * 0.9)
            Cov.append(np.eye(NUM_COMP) * 0.1)
            continue
        Xs = X[sel]
        Ys = Y[sel]
        Cxx = Xs.T @ Xs + 1e-3 * np.eye(NUM_COMP)
        Ak = np.linalg.solve(Cxx, Xs.T @ Ys).T
        # spectral-radius control (dynamics scale): |eig| <= 0.95
        rho = max(np.abs(np.linalg.eigvals(Ak)), default=0.0)
        if rho > 0.95:
            Ak = Ak * (0.95 / rho)
        A.append(Ak)
        res = Ys - Xs @ Ak.T
        Cov.append(np.cov(res.T) + 1e-4 * np.eye(NUM_COMP))
    # transition counts with stickiness
    Tmat = np.zeros((K, K))
    for k in range(K):
        sel = z[:-1] == k
        nxt = z[1:][sel]
        if len(nxt):
            for k2 in range(K):
                Tmat[k, k2] = (nxt == k2).mean()
    Tmat = Tmat + 20 * np.eye(K)          # stickiness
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
                    np.zeros(NUM_COMP), Cov[state])
                traj.append(cur[None])
            all_r.append(np.vstack(traj))
        return np.vstack(all_r)

    calibrate_variance(generate, Wtr, Cov)
    return generate


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
MODELS = ["deepar", "diffusion", "diffusion_state", "magi_lite", "rslsd_lite"]


def run(args):
    animals, meta = load_bundle(args.data)
    if args.animals:
        animals = animals[:args.animals]
    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    print(f"device={device}  animals={len(animals)}  epochs={args.epochs} "
          f"rollouts={args.rollouts}")

    results = {}
    for an in animals:
        W = an["W"]
        context = W[:CONTEXT]
        row = {}
        for name in MODELS:
            t0 = time.time()
            if name in ("deepar", "diffusion", "diffusion_state"):
                if args.skip_torch:
                    continue
                if name == "deepar":
                    gen = make_deepar(W, args.epochs, device)
                elif name == "diffusion":
                    gen = make_diffusion(W, args.epochs, device)
                else:
                    gen = make_diffusion(W, args.epochs, device,
                                         state_model=fit_state_model(W))
            elif name == "magi_lite":
                gen = make_magi_lite(W)
            else:
                gen = make_rslsd_lite(W)
            rng = np.random.default_rng(0)
            Wgen = gen(context, len(W) - CONTEXT, args.rollouts, rng)
            rep = metric_report(W[CONTEXT:], Wgen)
            rep["seconds"] = round(time.time() - t0, 1)
            row[name] = rep
            print(f"{an['name']:8s} {name:10s} " +
                  " ".join(f"{k}={v:.3f}" for k, v in rep.items()
                           if isinstance(v, float)))
        results[an["name"]] = row

    # aggregate
    agg = {}
    for name in MODELS:
        if all(name not in r for r in results.values()):
            continue
        keys = [k for k in next(iter(results.values()))[name]
                if isinstance(next(iter(results.values()))[name][k], float)]
        agg[name] = {k: float(np.mean([results[an][name][k]
                                       for an in results if name in results[an]]))
                     for k in keys}
    print("\n=== aggregate (mean over animals) ===")
    first = next(iter(agg.values()))
    hdr = f"{'model':10s} " + " ".join(f"{k:>12s}" for k in first if k != "seconds")
    print(hdr)
    for name in MODELS:
        if name in agg:
            v = agg[name]
            print(f"{name:10s} " + " ".join(f"{v[k]:12.4f}" for k in v if k != "seconds"))
    out = {"aggregate": agg, "animals": results, "meta": meta,
           "mode": args.mode, "epochs": args.epochs}
    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"wrote {args.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Generative-model bake-off in the TDE-RICA "
                    "occurrence space.")
    ap.add_argument("--mode", default="smoke",
                    help="smoke: 1 animal, 1 rollout, 2 epochs")
    ap.add_argument("--data", default=str(paths.bakeoff_data()))
    ap.add_argument("--out", default=str(paths.results_dir("bakeoff")
                                         / "bakeoff_results.json"))
    ap.add_argument("--animals", type=int, default=6)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-torch", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "smoke":
        args.animals = min(args.animals, 1)
        args.rollouts = 1
        args.epochs = 2
    run(args)


if __name__ == "__main__":
    main()
