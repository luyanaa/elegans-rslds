"""Distributional + dynamics metric suite for generated motif trajectories.

Canonical copy; bodies are byte-identical to the functions that lived in
bakeoff.py (and, for the four mirrored ones, compare_tderica.py) before
the toolbox restructure. Compare against the real occurrence trajectory
W (T, 14): no time alignment assumed.
"""
import numpy as np


def m_corr_mse(A, B):
    ra = np.corrcoef(A.T)
    rb = np.corrcoef(B.T)
    return float(np.mean((ra - rb) ** 2))


def m_std_ratio(A, B):
    return float(np.mean(B.std(0) / (A.std(0) + 1e-9)))


def m_tail_decay(B):
    n = len(B)
    if n < 400:
        return float("nan")
    return float(B[-200:].std(0).mean() / (B[:200].std(0).mean() + 1e-9))


def _w1_1d(a, b):
    a, b = np.sort(a), np.sort(b)
    if len(a) != len(b):
        n = max(len(a), len(b))
        a = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
        b = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)
    return float(np.mean(np.abs(a - b)))


def m_wasserstein(A, B, n_proj=50, seed=42):
    rng = np.random.default_rng(seed)
    K = A.shape[1]
    dirs = rng.standard_normal((n_proj, K))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return float(np.mean([_w1_1d(A @ d, B @ d) for d in dirs]))


def m_kl(A, B, n_bins=30, eps=1e-10):
    K = A.shape[1]
    out = []
    for k in range(K):
        lo = min(A[:, k].min(), B[:, k].min())
        hi = max(A[:, k].max(), B[:, k].max())
        edges = np.linspace(lo, hi, n_bins + 1)
        ha, _ = np.histogram(A[:, k], bins=edges, density=True)
        hb, _ = np.histogram(B[:, k], bins=edges, density=True)
        ha, hb = ha + eps, hb + eps
        ha /= ha.sum(); hb /= hb.sum()
        out.append(float(np.sum(ha * np.log(ha / hb))))
    return float(np.mean(out))


def m_kernel_transition(A, B, n_test=100, seed=42):
    Xa, Ya, Xb, Yb = A[:-1], A[1:], B[:-1], B[1:]
    allx = np.vstack([Xa, Xb])
    dd = np.linalg.norm(allx[:, None] - allx[None, :], axis=-1)
    sigma = np.median(dd[dd > 0]) or 1.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(allx), min(n_test, len(allx)), replace=False)
    test = allx[idx]
    out = []
    for X, Y in [(Xa, Ya), (Xb, Yb)]:
        d = np.linalg.norm(test[:, None] - X[None, :], axis=-1)
        Kx = np.exp(-d ** 2 / (2 * sigma ** 2))
        Kx /= Kx.sum(1, keepdims=True)
        mn = Kx @ Y
        diff = Y[None] - mn[:, None]
        out.append(mn)
    return float(np.mean(np.linalg.norm(out[0] - out[1], axis=1)))


def m_range_overlap(A, B):
    K = A.shape[1]
    ov = []
    for k in range(K):
        lo = max(A[:, k].min(), B[:, k].min())
        hi = min(A[:, k].max(), B[:, k].max())
        un = max(A[:, k].max(), B[:, k].max()) - min(A[:, k].min(), B[:, k].min())
        ov.append(max(0, hi - lo) / (un + 1e-12))
    return float(np.mean(ov))


def _cap(A, n=1500):
    if len(A) <= n:
        return A
    idx = np.linspace(0, len(A) - 1, n).astype(int)
    return A[idx]


def metric_report(Wreal, Wgen):
    A = _cap(Wreal)
    B = _cap(Wgen)
    return {
        "corr_mse": m_corr_mse(A, B),
        "std_ratio": m_std_ratio(A, B),
        "tail_decay": m_tail_decay(Wgen),
        "wasserstein": m_wasserstein(A, B),
        "kl_mean": m_kl(A, B),
        "kernel_transition": m_kernel_transition(A, B),
        "range_overlap": m_range_overlap(A, B),
    }
