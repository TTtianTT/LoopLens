"""Pilot v4 constructions (float64): Stage 20 radial-matched controls, Stage 21 donor groups, Stage 23 subspace
interventions. Rows are items; h = clean target-loop state, t = target delta, s = C (norm-matched source delta).
"""
from __future__ import annotations

import numpy as np

from ..v3.controls import cos, norms, unit

EPS = 1e-6


def dot(A, B):
    return (A * B).sum(1)


# ----------------------------------------------------------------------------- span(h, t)
def span_basis(H, T):
    """Row-wise orthonormal basis (q1, q2) of span(h, t) by two-pass Gram-Schmidt; sin(angle(h, t)) as rank check."""
    q1 = unit(H)
    tp = T - dot(T, q1)[:, None] * q1
    tp = tp - dot(tp, q1)[:, None] * q1
    sin = norms(tp) / np.maximum(norms(T), 1e-300)
    return q1, unit(tp), sin


def proj_S(X, q1, q2):
    return dot(X, q1)[:, None] * q1 + dot(X, q2)[:, None] * q2


def perp_S(X, q1, q2):
    """(I - QQ^T) X with two passes."""
    Y = X - proj_S(X, q1, q2)
    return Y - proj_S(Y, q1, q2)


def split_S(s, q1, q2):
    p = proj_S(s, q1, q2)
    return p, s - p


def double_matched(p, rnorm, Z, q1, q2):
    """p + |r| * unit((I - QQ^T) z): matches |delta|, <delta,h>, <delta,t> of s = p + r exactly."""
    return p + rnorm[:, None] * unit(perp_S(Z, q1, q2))


def subspace_cap_S(U, q1, q2, tol=1e-10):
    """Per-row basis of U ∩ S⊥ where U [d, k] has orthonormal columns. Returns coefficient bases
    Vn [n, k, k_cap] (columns span null(Q^T U) in U-coordinates) and the numerical rank of Q^T U per row."""
    M = np.stack([q1 @ U, q2 @ U], 1)                    # [n, 2, k]
    _, sv, Vt = np.linalg.svd(M, full_matrices=True)      # Vt [n, k, k]
    rank = (sv > tol * np.maximum(sv[:, :1], 1e-300)).sum(1)
    assert (rank == rank[0]).all(), "rank of Q^T U varies across rows"
    r = int(rank[0])
    return np.transpose(Vt[:, r:, :], (0, 2, 1)), r      # [n, k, k - r]


def draw_in_cap(U, Vn, rng):
    """Isotropic direction inside U ∩ S⊥ (never projected afterwards)."""
    n, k, kc = Vn.shape
    g = rng.standard_normal((n, kc))
    coef = np.einsum("nkc,nc->nk", Vn, g)
    return unit(coef @ U.T)


def matching_errors(H, T, s, delta):
    """Absolute errors of delta vs s (both float64) on the six Stage 20 matched quantities (relative scales)."""
    nh, nt = norms(H), norms(T)
    return {"norm": np.abs(norms(delta) - norms(s)) / nt,
            "cos_t": np.abs(cos(delta, T) - cos(s, T)),
            "dot_h": np.abs(dot(delta, H) - dot(s, H)) / (nh * nt),
            "cos_h": np.abs(cos(delta, H) - cos(s, H)),
            "post_norm": np.abs(norms(H + delta) - norms(H + s)) / nh,
            "dist_t": np.abs(norms(delta - T) - norms(s - T)) / nt}


def matching_summary(H, T, s, delta, max_rows=512):
    """Max errors in float64 and after the float32 cast of the injected state (h + delta), on the first max_rows rows
    (block-level diagnostic; every run's actually injected BF16 geometry is recorded by the runner)."""
    H, T, s, delta = H[:max_rows], T[:max_rows], s[:max_rows], delta[:max_rows]
    out = {f"fp64_{k}": float(v.max()) for k, v in matching_errors(H, T, s, delta).items()}
    d32 = (H + delta).astype(np.float32).astype(np.float64) - H
    s32 = (H + s).astype(np.float32).astype(np.float64) - H
    out.update({f"fp32_{k}": float(v.max()) for k, v in matching_errors(H, T, s32, d32).items()})
    return out


# ----------------------------------------------------------------------------- Stage 23 subspaces
def orthonormal_rows(G, rtol=1e-8):
    """Orthonormal basis (rows) of the row space of G [m, d] via SVD; returns basis, singular values, rank."""
    _, sv, Vt = np.linalg.svd(G, full_matrices=False)
    r = int((sv > rtol * sv[0]).sum()) if sv[0] > 0 else 0
    return Vt[:r], sv, r


def energy_basis(G, energy=0.99):
    """Unit-normalise rows of G, SVD, keep the smallest rank with >= energy of the squared Frobenius norm."""
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-300)
    _, sv, Vt = np.linalg.svd(Gn, full_matrices=False)
    e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    k = int(np.searchsorted(e, energy) + 1)
    return Vt[:k], k


def proj_rows(X, B, mask=None):
    """Row-wise projection of X [n, d] onto per-row bases B [n, k, d] (rows orthonormal; mask [n, k] for padding)."""
    c = np.einsum("nkd,nd->nk", B, X)
    if mask is not None:
        c = c * mask
    return np.einsum("nk,nkd->nd", c, B)


def extend_basis(B, mask, q1, q2):
    """Orthonormal basis of R' = span(R, h, t) ⊖ span(h, t), per row (padded [n, k, d]); returns B', mask'."""
    n, k, d = B.shape
    Bp = np.zeros_like(B)
    mk = np.zeros((n, k))
    for i in range(n):
        R = B[i][mask[i] > 0]
        R = R - np.outer(R @ q1[i], q1[i]) - np.outer(R @ q2[i], q2[i])
        R = R - np.outer(R @ q1[i], q1[i]) - np.outer(R @ q2[i], q2[i])
        if len(R) == 0:
            continue
        Q, sv, r = orthonormal_rows(R, 1e-8)
        Bp[i, :r] = Q
        mk[i, :r] = 1
    return Bp, mk


def interventions(s, T, H, B, mask, Bx, maskx, q1, q2, rng, n_dir):
    """Stage 23 F1-F5, F1x, F2x for one subspace. Returns dict name -> list of deltas (one per direction)."""
    d = s.shape[1]
    s_in = proj_rows(s, B, mask)
    s_out = s - s_in
    t_in = proj_rows(T, B, mask)
    out = {"F3_in_only": [s_in], "F4_out_only": [s_out]}

    def perp_R(Z):
        Y = Z - proj_rows(Z, B, mask)
        return Y - proj_rows(Y, B, mask)

    for name, nd in (("F1_keep_in", n_dir["F1"]), ("F2_keep_out", n_dir["F2"]), ("F5_in_matched", n_dir["F5"])):
        out[name] = []
        for _ in range(nd):
            Z = rng.standard_normal((len(s), d))
            if name == "F1_keep_in":
                out[name].append(s_in + norms(s_out)[:, None] * unit(perp_R(Z)))
            elif name == "F2_keep_out":
                out[name].append(s_out + norms(s_in)[:, None] * unit(proj_rows(Z, B, mask)))
            else:
                bh = unit(t_in)
                cr = cos(s_in, t_in)
                zi = proj_rows(Z, B, mask)
                zi = zi - dot(zi, bh)[:, None] * bh
                a2 = norms(s_in)[:, None] * (cr[:, None] * bh + np.sqrt(np.clip(1 - cr ** 2, 0, None))[:, None] * unit(zi))
                Z2 = rng.standard_normal((len(s), d))
                out[name].append(a2 + norms(s_out)[:, None] * unit(perp_R(Z2)))
    # extended: R+ = span(R, h, t); R' = R+ ⊖ S
    sS = proj_S(s, q1, q2)
    sR = proj_rows(s - sS, Bx, maskx)
    keep = sS + sR
    rest = s - keep
    out["F1x_keep_Rplus"], out["F2x_rand_Rprime"] = [], []

    def perp_Rplus(Z):
        Y = perp_S(Z, q1, q2)
        Y = Y - proj_rows(Y, Bx, maskx)
        Y = perp_S(Y, q1, q2)
        return Y - proj_rows(Y, Bx, maskx)

    for _ in range(n_dir["F1x"]):
        out["F1x_keep_Rplus"].append(keep + norms(rest)[:, None] * unit(perp_Rplus(rng.standard_normal((len(s), d)))))
    for _ in range(n_dir["F2x"]):
        zr = proj_rows(perp_S(rng.standard_normal((len(s), d)), q1, q2), Bx, maskx)
        out["F2x_rand_Rprime"].append(sS + rest + norms(sR)[:, None] * unit(zr))
    return out
