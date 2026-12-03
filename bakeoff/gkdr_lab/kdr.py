"""Memory-safe numpy port of gKDR_codes/KernelDeriv_chol.m.

The shipped MATLAB computes
    Hy = reshape(Ty * reshape(H, [N, N*M]), [r*N, M]);  R = Hy' * Hy
with H(:,:,m) = ((x_i,m - x_j,m)/sgx^2) .* Kx.  Materialising H (N*N*M) is
what OOMs at N=1141 (46 GB).  Here H is built one feature at a time and only
the (r*N, bs) block of Hy is held, so peak memory is O(N^2 + r*N*bs).
"""
import numpy as np


def gauss_gram(X, sigma):
    sq = (X * X).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * (X @ X.T)
    np.maximum(D, 0, out=D)
    return np.exp(-D / (2 * sigma * sigma))


def sqdist_1d(a, b):
    """sqdist(a,b) for vectors/matrices of 1-D points (columns)."""
    a = np.atleast_2d(np.asarray(a, float))
    b = np.atleast_2d(np.asarray(b, float))
    aa = (a * a).sum(0).ravel()
    bb = (b * b).sum(0).ravel()
    ab = (a.T @ b)
    return np.abs(aa[:, None] + bb[None, :] - 2 * ab)


def chol_inc_gauss(x, sigma, tol):
    """Port of chol_inc_gauss.m (x is (dim, n))."""
    n = x.shape[1]
    Pvec = np.arange(n)
    diagG = np.ones(n)
    G = np.zeros((n, n))
    i = 0
    while diagG[i:].sum() > tol and i < n:
        if i > 0:
            jast = i + int(np.argmax(diagG[i:]))
            Pvec[[i, jast]] = Pvec[[jast, i]]
            G[[i, jast], :i] = G[[jast, i], :i]
        else:
            jast = 0
        G[i, i] = np.sqrt(diagG[jast])
        if i < n - 1:
            newAcol = np.exp(-0.5 / sigma ** 2
                             * sqdist_1d(x[:, Pvec[i + 1:]], x[:, Pvec[i]])).ravel()
            if i > 0:
                G[i + 1:, i] = (newAcol - G[i + 1:, :i] @ G[i, :i]) / G[i, i]
            else:
                G[i + 1:, i] = newAcol / G[i, i]
        if i < n - 1:
            diagG[i + 1:] = 1 - (G[i + 1:, :i + 1] ** 2).sum(1)
        i += 1
    return G[:, :i], Pvec


def median_dist(X):
    """MedianDist.m"""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] < 2:
        return 1.0
    sq = (X * X).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * (X @ X.T)
    np.maximum(D, 0, out=D)
    iu = np.triu_indices(X.shape[0], 1)
    vals = np.sqrt(D[iu])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return max(float(X.std()), np.sqrt(np.finfo(float).eps))
    s = float(np.median(vals))
    return s if np.isfinite(s) and s > 0 else 1.0


def kernel_deriv_chol(X, Y, K, sgx, sgy, eps=1e-5, tol=1e-6, block=64,
                      mem_limit=2.5e9):
    N, M = X.shape
    Gc, Pvec = chol_inc_gauss(np.asarray(Y, float).reshape(1, -1), sgy, tol)
    Ry = Gc[np.argsort(Pvec, kind="stable"), :]
    r = Ry.shape[1]
    Kx = gauss_gram(X, sgx)
    Ty = np.linalg.solve((Kx + (N * eps) * np.eye(N)).T, Ry).T   # (r, N)
    rN = r * N
    if rN * M * 8 > mem_limit:
        Hy = np.memmap("/tmp/kdr_hy.dat", dtype=np.float64, mode="w+",
                       shape=(rN, M))
    else:
        Hy = np.empty((rN, M))
    for start in range(0, M, block):
        stop = min(M, start + block)
        for k, m in enumerate(range(start, stop)):
            diff = X[:, m][:, None] - X[:, m][None, :]
            Hm = (diff / sgx ** 2) * Kx
            Hy[:, start + k] = (Ty @ Hm).ravel(order="F")
    R = Hy.T @ Hy if isinstance(Hy, np.memmap) is False else _mtm(Hy)
    w, V = np.linalg.eigh(np.asarray(R))
    order = np.argsort(w)[::-1]
    B = V[:, order[:K]]
    return B, np.asarray(R), float(w[order[:K]].sum()), Kx, r


def _mtm(H, block=128):
    """H.T @ H evaluated column-block-wise (memmap-safe)."""
    M = H.shape[1]
    R = np.zeros((M, M))
    for s in range(0, M, block):
        e = min(M, s + block)
        R[s:e, :] = np.asarray(H[:, s:e]).T @ np.asarray(H)
    return R
