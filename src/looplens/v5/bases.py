"""Pilot v5 subspace bases and subspace interventions (float64).

Pooled gradient bases follow the v4 `shared_basis` construction exactly: every gradient row (one margin, one state) is
unit-normalised, all rows are stacked and the right singular vectors of the stacked matrix are the basis (computed from
the d x d Gram matrix). This is *not* per-example PCA followed by subspace aggregation.

Interventions for a global basis R (rows U [k, d], orthonormal) on an input update x (the norm-matched source oracle
s = C, the target oracle t, or a predicted update), with S = span(h, t) per item:
  F3 = P_R x                         F4 = x - P_R x
  F6 = |x| unit(P_R x)               (energy-matched F3: the projected direction at the full update norm)
  F1 = P_R x + |x_out| unit((I - P_R) z)          F2 = x_out + |x_in| unit(P_R z)
  F1x = P_S x + P_R' x + |rest| unit((I - P_S - P_R') z),   R' = span(R, h, t) minus S  (v4 definition)
  F2x = P_S x + rest + |P_R' x| unit(P_R' z)
"""
from __future__ import annotations

import numpy as np

from ..v3.controls import norms, unit

RANKS = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
KMAX = 128


def dot(A, B):
    return (A * B).sum(1)


# ----------------------------------------------------------------------------- construction
def gram_svd(X, kmax=KMAX):
    """Right singular vectors / values of X [m, d] (float64) via the Gram matrix; returns Vt [min(kmax, d), d], sv [d]."""
    X = np.asarray(X, np.float64)
    G = X.T @ X
    ev, V = np.linalg.eigh(G)
    o = np.argsort(ev)[::-1]
    ev, V = np.clip(ev[o], 0, None), V[:, o]
    return V[:, :kmax].T.copy(), np.sqrt(ev)


def spectrum_stats(sv, n_rows, kmax=KMAX):
    e = np.cumsum(sv ** 2) / max(np.sum(sv ** 2), 1e-300)
    out = {"n_rows": int(n_rows), "num_rank_1e-3": int((sv > 1e-3 * sv[0]).sum()), "num_rank_1e-6": int((sv > 1e-6 * sv[0]).sum())}
    for q in (0.5, 0.8, 0.9, 0.95, 0.99):
        out[f"k_e{int(q * 100)}"] = int(np.searchsorted(e, q) + 1)
    for r in RANKS:
        out[f"energy_r{r}"] = float(e[min(r, len(e)) - 1])
    out["k_free"] = min(64, out["k_e90"])  # v4 rule: 90 % energy, at most 64
    return out


def pooled_basis(rows, kmax=KMAX, unit_rows=True):
    X = np.asarray(rows, np.float64).reshape(-1, np.asarray(rows).shape[-1])
    if unit_rows:
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300)
    U, sv = gram_svd(X, kmax)
    return {"U": U, "sv": sv, **spectrum_stats(sv, len(X), kmax)}


def delta_pca(D, kmax=KMAX):
    """Uncentred PCA of update vectors (v4 R_emp construction, without the unit normalisation)."""
    return pooled_basis(D, kmax, unit_rows=False)


def act_pca(H, kmax=KMAX):
    """Centred PCA of clean activations."""
    H = np.asarray(H, np.float64)
    return pooled_basis(H - H.mean(0), kmax, unit_rows=False)


def editor_output_basis(Xs, Y, lam_rel, kmax=KMAX):
    """Output space of the ridge reduced-rank regression of Y on Xs (top right singular vectors of
    A = (S + lam I)^{-1/2} Sxy, the RRR solution path; looplens.editors.rrr)."""
    Xs, Y = np.asarray(Xs, np.float64), np.asarray(Y, np.float64)
    Xc, Yc = Xs - Xs.mean(0), Y - Y.mean(0)
    n, d = Xc.shape
    S = Xc.T @ Xc / n
    Sxy = Xc.T @ Yc / n
    lam = lam_rel * np.trace(S) / d
    ev, V = np.linalg.eigh(S)
    inv = (V / np.sqrt(np.clip(ev, 0, None) + lam)) @ V.T
    A = inv @ Sxy
    _, sv, Vt = np.linalg.svd(A, full_matrices=False)
    return {"U": Vt[:kmax].copy(), "sv": sv, **spectrum_stats(sv, n, kmax)}


def random_basis(d, k, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return {"U": Q.T.copy(), "sv": np.ones(k), "n_rows": 0, "k_free": 48}


# ----------------------------------------------------------------------------- geometry
def principal_cos(A, B):
    """Cosines of the principal angles between row spaces of A [ka, d] and B [kb, d] (orthonormal rows)."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros(0)
    return np.clip(np.linalg.svd(A @ B.T, compute_uv=False), 0, 1)


def overlap_stats(A, B):
    c = principal_cos(A, B)
    th = np.arccos(c)
    return {"mean_cos2": float((c ** 2).sum() / min(len(A), len(B))), "grassmann": float(np.sqrt((th ** 2).sum())),
            "shared_dim": float((c ** 2).sum()), "n_cos_gt_0.9": int((c > 0.9).sum()), "max_cos": float(c.max())}


# ----------------------------------------------------------------------------- global-basis projections
def proj(X, U):
    return (X @ U.T) @ U


def perp(X, U):
    Y = X - proj(X, U)
    return Y - proj(Y, U)


def _proj_S(X, q1, q2):
    return dot(X, q1)[:, None] * q1 + dot(X, q2)[:, None] * q2


def proj_Rprime(Y, U, q1, q2, tol=1e-10):
    """Per-row projection onto R' = span((I - P_S) U^T), S = span(q1, q2) (orthonormal per row).
    W = (I - P_S) U^T; W^T W = I - A A^T with A = U [q1 q2]; P = W (W^T W)^+ W^T, pseudo-inverse in closed form from
    the SVD of A (rank <= 2)."""
    a, b = q1 @ U.T, q2 @ U.T                       # [n, k]
    c = Y @ U.T - a * dot(Y, q1)[:, None] - b * dot(Y, q2)[:, None]   # W^T y
    A = np.stack([a, b], 2)                         # [n, k, 2]
    Ua, sa, _ = np.linalg.svd(A, full_matrices=False)  # Ua [n, k, 2]
    lam = 1 - sa ** 2
    inv = np.where(lam > tol, 1 / np.maximum(lam, tol), 0.0)
    cu = np.einsum("nkr,nk->nr", Ua, c)
    y = c - np.einsum("nkr,nr->nk", Ua, cu) + np.einsum("nkr,nr->nk", Ua, inv * cu)
    return y @ U - q1 * dot(y, a)[:, None] - q2 * dot(y, b)[:, None]


def interventions_global(X, U, q1, q2, rng, which):
    """Deltas for the requested interventions (subset of F1 F2 F3 F4 F6 F1x F2x) of input updates X [n, d]."""
    n, d = X.shape
    xin = proj(X, U)
    xout = X - xin
    out = {}
    if "F3" in which:
        out["F3"] = xin
    if "F4" in which:
        out["F4"] = xout
    if "F6" in which:
        out["F6"] = norms(X)[:, None] * unit(xin)
    if "F1" in which:
        out["F1"] = xin + norms(xout)[:, None] * unit(perp(rng.standard_normal((n, d)), U))
    if "F2" in which:
        out["F2"] = xout + norms(xin)[:, None] * unit(proj(rng.standard_normal((n, d)), U))
    if "F1x" in which or "F2x" in which:
        sS = _proj_S(X, q1, q2)
        sR = proj_Rprime(X, U, q1, q2)
        rest = X - sS - sR
        if "F1x" in which:
            Z = rng.standard_normal((n, d))
            for _ in range(2):
                Z = Z - _proj_S(Z, q1, q2)
                Z = Z - proj_Rprime(Z, U, q1, q2)
            out["F1x"] = sS + sR + norms(rest)[:, None] * unit(Z)
        if "F2x" in which:
            Z = proj_Rprime(rng.standard_normal((n, d)), U, q1, q2)
            out["F2x"] = sS + rest + norms(sR)[:, None] * unit(Z)
    return out


def geometry_global(s, t, U, q1, q2, need_rprime=True):
    """Per-item energy fractions and projected cosine for basis U."""
    sin, tin = proj(s, U), proj(t, U)
    ss, tt = dot(s, s), dot(t, t)
    out = {"frac_s_in": dot(sin, sin) / ss, "frac_t_in": dot(tin, tin) / tt,
           "cos_sin_tin": dot(sin, tin) / np.maximum(norms(sin) * norms(tin), 1e-300)}
    if need_rprime:
        sR = proj_Rprime(s, U, q1, q2)
        out["frac_s_Rprime"] = dot(sR, sR) / ss
    return out
