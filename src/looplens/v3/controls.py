"""Pilot v3: construction of matched control deltas (Stage 14/15), all in float64.

Notation (per row): dj = target oracle delta, di = source delta, u = dj / |dj|, c = cos(di, dj).
Every builder returns deltas [n, d] (float64) and leaves norm / cosine checks to ``check``.
"""
from __future__ import annotations

import hashlib

import numpy as np

EPS = 1e-6


def seed_for(*parts) -> np.random.SeedSequence:
    """Deterministic seed from string parts and the v3 base seed 20261219."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return np.random.SeedSequence([20261219, int.from_bytes(h[:8], "little")])


def norms(X):
    return np.linalg.norm(X, axis=1)


def unit(X):
    n = norms(X)
    return X / np.maximum(n, 1e-300)[:, None]


def cos(A, B):
    return (A * B).sum(1) / (norms(A) * norms(B) + 1e-300)


def orth_unit(R, u):
    """v = unit(R - <R,u>u) for unit rows u. Returns v and |R_perp|/|R| (degeneracy indicator)."""
    Rp = R - (R * u).sum(1, keepdims=True) * u
    # second Gram-Schmidt pass for numerical orthogonality
    Rp = Rp - (Rp * u).sum(1, keepdims=True) * u
    return unit(Rp), norms(Rp) / np.maximum(norms(R), 1e-300)


def matched(dj, c, v, alpha=1.0):
    """alpha * |dj| * (c u + sqrt(1 - c^2) v); c may be per-row array or scalar; v unit and orthogonal to u."""
    u = unit(dj)
    c = np.broadcast_to(np.asarray(c, np.float64), (len(dj),))[:, None]
    a = np.broadcast_to(np.asarray(alpha, np.float64), (len(dj),))[:, None]
    return a * norms(dj)[:, None] * (c * u + np.sqrt(np.clip(1 - c ** 2, 0, None)) * v)


def iso_dirs(n, d, rng):
    return rng.standard_normal((n, d))


def cov_dirs(n, Zc, rng):
    """r ~ N(0, Sigma) with Sigma = Zc^T Zc / (m-1) (Zc: centred training deltas [m, d])."""
    m = Zc.shape[0]
    eps = rng.standard_normal((n, m))
    return (eps @ Zc) / np.sqrt(m - 1)


def subspace_dirs(n, P, rng):
    """r uniform (isotropic Gaussian) in span(P) (P: [d, k] orthonormal columns)."""
    return rng.standard_normal((n, P.shape[1])) @ P.T


def check(delta, dj, target_norm, target_cos, v=None):
    """Construction errors (float64): relative norm error, cosine error, orthogonality error."""
    u = unit(dj)
    out = {"norm_err": float(np.max(np.abs(norms(delta) - target_norm) / np.maximum(target_norm, 1e-300))),
           "cos_err": float(np.max(np.abs(cos(delta, u) - target_cos)))}
    if v is not None:
        out["orth_err"] = float(np.max(np.abs((v * u).sum(1))))
        out["unit_err"] = float(np.max(np.abs(norms(v) - 1)))
    return out


def pca_subspace(Z, energy=0.9, kmax=64):
    """Uncentred PCA of rows of Z. Returns P [d, k], k, explained-energy curve."""
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    k = int(np.searchsorted(e, energy) + 1)
    k = min(k, kmax)
    return Vt[:k].T.copy(), k, e
