"""Shared data transforms: time-delay embedding and motif projection.

Extracted from the (semantically identical) copies that lived in
linearity.py / followups.py / driftrobust.py / plateau.py.
"""
import numpy as np


def delayembed(X, dim):
    """(T, N) -> (T - dim + 1, dim, N) delay-coordinate tensor."""
    T, N = X.shape
    return np.stack([X[p:T - dim + 1 + p] for p in range(dim)], axis=1)


def project(tcrs_embed, coeff, num_comp=14):
    """Least-squares project a delay tensor onto the motif coefficients.

    tcrs_embed: (T, d, N); coeff: (num_comp, d, N) as in coeffEmbed2.
    Returns W: (T, num_comp) occurrence trajectories.
    """
    T, d, N = tcrs_embed.shape
    W, *_ = np.linalg.lstsq(coeff.reshape(num_comp, d * N).T,
                            tcrs_embed.reshape(T, d * N).T, rcond=None)
    return W.T
