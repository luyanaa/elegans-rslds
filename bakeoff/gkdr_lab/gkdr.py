"""Numpy re-implementation of the shipped gKDR-GMM pipeline.

Mirrors (as closely as practical) the MATLAB/Octave code in
  <Drive>/gKDR-GMM/{codes,utilities,gKDR_codes}
for the fixed configuration used by the bakeoff:
  link=indirect, embed_width=30, embed_step=10, time_step=5, nahead=5,
  kGMM=2, candx=1, eps=1e-5, max_training_rows=200, use_salt_input=true.

Only the parts needed for the C/A/B experiments are implemented.  The salt
column is reproduced structurally (column 0 of real_predict) but never enters
a predictor: the cleaned data labels are numeric tracking ids, so no target
matches cfg.saltsensors and no seli list contains 0 (verified against the
shipped savedata: selicell entries are strictly positive).
"""
import os
import re
import zipfile

import numpy as np
import scipy.io as sio

ROOT = "/Users/yanlu/Documents/elegans/bakeoff"
WORK = os.path.join(ROOT, "gkdr_work")
DRIVE = ("/Users/yanlu/Library/CloudStorage/"
         "GoogleDrive-arkw.hideki@gmail.com/マイドライブ")
DATA = os.path.join(DRIVE, "cleandata_smoothened2")

W = 30           # embed_width
STEP = 10        # embed_step
TS = 5           # time_step
AHEAD = 5        # nahead
K_GMM = 2
EPS = 1e-5
CANDX = 1.0
MAX_ROWS = 200
SALTS = {"ASEL", "ASER", "BAGL", "BAGR", "AWCL", "AWCR", "ASHL", "ASHR"}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_sample(sid):
    m = sio.loadmat(os.path.join(WORK, "common_data", f"sample{sid}_data.mat"))
    return dict(
        sid=sid,
        data=np.asarray(m["data"], float),
        uniq=[str(np.ravel(x)[0]) for x in m["uniqNames"].ravel()],
        targetcells=np.asarray(m["targetcells"], float).ravel().astype(int),
        names=[str(np.ravel(x)[0]) for x in m["targetcellnames"].ravel()],
    )


def read_timing(sid):
    """startframe, period for sample sid (read_stimulation_timing.m)."""
    path = os.path.join(DATA, "stimulation_timing.xlsx")
    with zipfile.ZipFile(path) as z:
        xml = z.read("xl/worksheets/sheet1.xml").decode()
    rows = re.findall(r"<row[^>]*>(.*?)</row>", xml)
    row = rows[sid]  # workbook data starts at xml row 2 -> sample 1 = rows[1]
    vals = {}
    for ref, body in re.findall(r'<c[^>]*r="([A-Z]+)\d+"[^>]*>(.*?)</c>', row):
        m = re.search(r"<v>(.*?)</v>", body)
        if m:
            vals[ref] = float(m.group(1))
    return vals["F"], vals["G"]


def salt_vector(n, sid):
    """generatesalt.m"""
    start, period = read_timing(sid)
    x = np.arange(1, n + 1) - start
    y = np.abs(np.sin(x / period * np.pi)) ** 0.25 * np.sign(np.sin(x / period * np.pi))
    y[: int(np.floor(start))] = 0.0
    return y


def design(sample, keep_rows=None):
    """Delay-embedded design matrices for every target.

    Returns (lags[N, Mt, W], Y[N, Mt], idx[N]) with idx the 0-based raw frames
    of the "now" sample of each row (same rows as embed4D for train_span
    [1, nframes]).
    """
    d = sample["data"]
    tc = sample["targetcells"]
    D = d[:, tc - 1]
    n = D.shape[0]
    salt = salt_vector(n, sample["sid"])
    start = 1 + (W - 1) * STEP          # 291
    end = n - AHEAD                     # 5995
    idx = np.arange(start, end + 1, TS) - 1
    S = np.column_stack([salt, D])
    lags = np.stack([S[idx + (j - (W - 1)) * STEP, :] for j in range(W)], 2)
    Y = D[idx + AHEAD, :]
    if keep_rows is not None:
        lags, Y, idx = lags[keep_rows], Y[keep_rows], idx[keep_rows]
    return lags, Y, idx


def subsample_rows(n, m=MAX_ROWS):
    """round(linspace(1, n, m)) unique, 0-based (MATLAB round: half away)."""
    x = np.linspace(1, n, m)
    r = np.floor(x + 0.5).astype(int)
    return np.unique(r) - 1


def select_sources(sample, targeti, selistart=0):
    """Port of select_source_cells (link='indirect').

    Returns 0-based source indices into [salt, target_0, ...]: 0 is salt,
    k (1..Mt) is target k-1.  Order matches the MATLAB seli exactly.
    """
    names = sample["names"]
    target = names[targeti]
    mt = len(names)
    seli = [i + 1 for i in range(mt)]
    conn_f = os.path.join(DRIVE, "gKDR-GMM", "metadata", "conneurons.csv")
    mat_f = os.path.join(DRIVE, "gKDR-GMM", "metadata", "multiconmatrix.csv")
    if os.path.exists(conn_f) and os.path.exists(mat_f):
        net = [ln.strip() for ln in open(conn_f) if ln.strip()]
        if target in net:
            C = np.loadtxt(mat_f, delimiter=",")
            cellc = net.index(target)
            if C.shape[0] >= cellc + 1:
                connected = np.flatnonzero(C[:, cellc] == 1).tolist()
                if "indirect" == "indirect":
                    expanded = list(connected)
                    for c in connected:
                        if net[c] not in names:
                            expanded.extend(np.flatnonzero(C[:, c] == 1).tolist())
                    connected = np.unique(np.array(expanded, dtype=int)).tolist()
                conn_names = set(net[c] for c in connected)
                seli = [i + 1 for i, nm in enumerate(names) if nm in conn_names]
                if targeti + 1 not in seli:
                    seli = [targeti + 1] + seli
    if selistart == 0 and target in SALTS:
        tpos = targeti + 1
        seli = [tpos, 0] + [x for x in seli if x != tpos]
    return np.array(seli, dtype=int)


# --------------------------------------------------------------------------
# GMM (GMMfit.m / gmm_pdf.m / conditional_GMM.m / gmm_sample.m)
# --------------------------------------------------------------------------
def gom(x):
    return np.floor(x + 0.5)


def gmm_fit(X, k=K_GMM, iters=200):
    X = np.asarray(X, float)
    X = X[np.isfinite(X).all(1)]
    n, d = X.shape
    scale = max(1.0, X.var(0, ddof=1).mean())
    reg = 1e-6 * scale
    Xc = X - X.mean(0)
    base = (Xc.T @ Xc) / n
    base = (base + base.T) / 2 + reg * np.eye(d)
    order = np.argsort(X[:, 0], kind="stable")
    mi = gom(np.linspace(1, n, k + 2)).astype(int)[1:-1] - 1
    mu = X[order[mi], :].copy()
    Sigma = np.repeat(base[None, :, :], k, 0)
    w = np.full(k, 1.0 / k)
    prev = -np.inf
    ll = -np.inf
    for it in range(1, iters + 1):
        logp = np.empty((n, k))
        for c in range(k):
            logp[:, c] = np.log(w[c]) + _gauss_logpdf(X, mu[c], Sigma[c])
        rm = logp.max(1, keepdims=True)
        sc = np.exp(logp - rm)
        nz = sc.sum(1, keepdims=True)
        nz[nz <= 0] = 1.0
        resp = sc / nz
        ll = float(np.sum(rm + np.log(nz)))
        cnt = np.maximum(resp.sum(0), np.finfo(float).eps)
        w = cnt / cnt.sum()
        mu = (resp.T @ X) / cnt[:, None]
        for c in range(k):
            ctr = X - mu[c]
            Sigma[c] = (ctr.T * resp[:, c]) @ ctr / cnt[c] + reg * np.eye(d)
            Sigma[c] = (Sigma[c] + Sigma[c].T) / 2
        if abs(ll - prev) <= 1e-8 * max(1.0, abs(ll)):
            break
        prev = ll
    return dict(mu=mu, Sigma=Sigma, prop=w, iters=it, nll=-ll)


def _safe_chol(S):
    S = (S + S.T) / 2
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        d = S.shape[0]
        return np.linalg.cholesky(S + 1e-8 * np.eye(d))


def _gauss_logpdf(X, mu, S):
    L = _safe_chol(S + 1e-10 * np.eye(S.shape[0]))
    d = X.shape[1]
    z = np.linalg.solve(L, (X - mu).T).T
    return (-0.5 * (z * z).sum(1) - np.log(np.diag(L)).sum()
            - 0.5 * d * np.log(2 * np.pi))


def _pdf_regularized(xi, mu, S):
    d = len(xi)
    S = (S + S.T) / 2
    if S.shape[0] != d or not np.isfinite(S).all():
        S = np.eye(d)
    jit = 1e-8 * max(1.0, np.trace(S) / max(1, d))
    S = S + jit * np.eye(d)
    return float(np.exp(_gauss_logpdf(xi[None, :], mu, S)[0]))


def conditional_gmm(gm, xi):
    xi = np.asarray(xi, float).ravel()
    k = gm["mu"].shape[0]
    d = gm["mu"].shape[1] - 1
    mu_y = np.empty(k)
    var_y = np.empty(k)
    w = np.empty(k)
    for c in range(k):
        mx = gm["mu"][c, :d]
        S = gm["Sigma"][c]
        Sxx = (S[:d, :d] + S[:d, :d].T) / 2 + 1e-8 * np.eye(d)
        Syx = S[-1, :d]
        Sxy = S[:d, -1]
        Syy = S[-1, -1]
        corr = np.linalg.solve(Sxx, Syx)          # row vector sigma_yx * inv(Sxx)
        mu_y[c] = gm["mu"][c, -1] + corr @ (xi - mx)
        var_y[c] = max(Syy - corr @ Sxy, 1e-8)
        w[c] = gm["prop"][c] * _pdf_regularized(xi, mx, Sxx)
    if w.sum() <= 0 or not np.isfinite(w).all():
        w = np.ones(k) / k
    else:
        w = w / w.sum()
    return mu_y, var_y, w


def gmm_predict(source_test, gm, B, rng):
    """GMMpredict.m: one bounded conditional sample per input row."""
    z = np.asarray(source_test, float) @ B
    y = np.empty(len(z))
    for i, xi in enumerate(z):
        mu_y, var_y, w = conditional_gmm(gm, xi)
        ok = False
        for _ in range(100):
            c = rng.choice(len(w), p=w)
            cand = mu_y[c] + np.sqrt(var_y[c]) * rng.standard_normal()
            if -3.0 <= cand <= 3.0:
                y[i] = cand
                ok = True
                break
        if not ok:
            y[i] = float(w @ mu_y)
    return y


def gmm_predict_mean(source_test, gm, B):
    z = np.asarray(source_test, float) @ B
    out = np.empty(len(z))
    for i, xi in enumerate(z):
        mu_y, _, w = conditional_gmm(gm, xi)
        out[i] = w @ mu_y
    return out


def gmm_predict_single(prev_row, gm, B, rng):
    """Single-row conditional sample (identical to gmm_predict on 1 row)."""
    return float(gmm_predict(prev_row, gm, B, rng)[0])


# --------------------------------------------------------------------------
# free run (gKDR_GMM_freerun.m), no salt as predictor
# --------------------------------------------------------------------------
def freerun(sample, Bs, gms, selis, predict, rng, freerun_length=3000,
            target_idx=None):
    """gKDR_GMM_freerun.m.  rp is always (nx, 1+Mt) with salt in column 0;
    target_idx restricts which targets are actually simulated."""
    nframes = sample["data"].shape[0]
    nc = len(np.arange(0, nframes, TS))
    nx = len(np.arange(0, nframes + freerun_length + 1, TS))
    Dall = sample["data"][:, sample["targetcells"] - 1]
    mt_all = Dall.shape[1]
    if target_idx is None:
        target_idx = list(range(mt_all))
    rp = np.full((nx, mt_all + 1), np.nan)
    rp[:nc, 1:] = Dall[np.arange(0, nc * TS, TS)][:nc]
    nonsim = np.setdiff1d(np.arange(mt_all), np.asarray(target_idx, int))
    rp[nc:, 1 + nonsim] = rp[nc - 1, 1 + nonsim]   # hold last real value
    salt = salt_vector(nframes + freerun_length + 1, sample["sid"])
    rp[:, 0] = salt[np.arange(0, nx * TS, TS)][:nx]
    ets = STEP // TS
    ahs = AHEAD // TS
    for ti in range(1, nx - nc + 1):
        for t, tgt in enumerate(target_idx):
            first = nc + ti - ahs - ets * (W - 1)
            last = nc + ti - ahs
            rows = np.arange(first, last + 1, ets) - 1
            src = rp[rows][:, selis[t]].T.ravel().reshape(1, -1)
            rp[nc + ti - 1, tgt + 1] = predict(src, Bs[t], gms[t], rng)
    return rp


def freerun_metrics(rp, sample, horizon=None, target_idx=None):
    nframes = sample["data"].shape[0]
    nc = len(np.arange(0, nframes, TS))
    tc = sample["targetcells"]
    cols = np.arange(len(tc)) if target_idx is None else np.asarray(target_idx, int)
    D = sample["data"][:, tc[cols] - 1]
    real = D[np.arange(0, nc * TS, TS)][:nc]
    sim = rp[nc:][:, 1 + cols]
    if horizon:
        sim = sim[:horizon]
    sr = sim.std(0) / (real.std(0) + 1e-12)
    d = np.abs(np.diff(sim, axis=0))
    med_step = np.median(d) + 1e-12
    ac = np.array([np.corrcoef(sim[:-1, j], sim[1:, j])[0, 1]
                   if sim[:, j].std() > 0 else np.nan
                   for j in range(sim.shape[1])])
    return dict(std_ratio=float(np.mean(sr)),
                std_ratio_med=float(np.median(sr)),
                jump_ratio=float(d.max() / med_step),
                lag1=float(np.nanmean(ac)),
                flat_cells=int((sim.std(0) < 1e-6).sum()))
