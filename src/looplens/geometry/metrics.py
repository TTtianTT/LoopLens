"""Representation-geometry metrics between sites (same inputs, same token position)."""
from __future__ import annotations

import numpy as np
import scipy.linalg


def robust_svd(M, compute_uv=True):
    """numpy gesdd, falling back to LAPACK gesvd (scipy) when gesdd fails to converge; the fallback is silent."""
    try:
        return np.linalg.svd(M, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(M, full_matrices=False, compute_uv=compute_uv, lapack_driver="gesvd")


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    # linear CKA in feature form: ||X^T Y||_F^2 / (||X^T X||_F ||Y^T Y||_F), columns centred
    xy = np.linalg.norm(X.T @ Y, "fro") ** 2
    xx = np.linalg.norm(X.T @ X, "fro")
    yy = np.linalg.norm(Y.T @ Y, "fro")
    return float(xy / (xx * yy))


def cos_rows(A, B):
    return np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)


def spectrum(X):
    Xc = X - X.mean(0)
    s = robust_svd(Xc, compute_uv=False)
    return s ** 2 / max(len(X) - 1, 1)


def effective_rank(lam):
    p = lam / lam.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def participation_ratio(lam):
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def basis(M, k):
    """Orthonormal basis (d x k) of the top-k principal directions of rows of M (rows already centred)."""
    U, s, Vt = robust_svd(M)
    return Vt[:k].T


def principal_angles(Q1, Q2):
    s = robust_svd(Q1.T @ Q2, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def captured_variance(Q, M):
    """Fraction of the (centred) variance of rows M captured by the subspace spanned by Q."""
    tot = (M ** 2).sum()
    return float(((M @ Q) ** 2).sum() / tot) if tot > 0 else np.nan


def procrustes(Xs, Xt):
    """Orthogonal Q minimising ||Xs Q - Xt||_F (inputs already centred)."""
    U, _, Vt = robust_svd(Xs.T @ Xt)
    return U @ Vt


def procrustes_residual(Xs_tr, Xt_tr, Xs_te, Xt_te, scale=True):
    """Fit centred (optionally scaled) orthogonal map on train rows; relative residual on test rows."""
    ms, mt = Xs_tr.mean(0), Xt_tr.mean(0)
    A, B = Xs_tr - ms, Xt_tr - mt
    Q = procrustes(A, B)
    c = float(np.trace((A @ Q).T @ B) / (A ** 2).sum()) if scale else 1.0
    At, Bt = Xs_te - ms, Xt_te - mt
    return float(np.linalg.norm(c * At @ Q - Bt) / np.linalg.norm(Bt)), Q, c


def class_centroids(X, y, C):
    return np.stack([X[y == c].mean(0) for c in range(C)])
