"""Task-independent cross-site alignment maps fitted on paired unlabeled token states.

A map A_{j->i}: z = (h - m_src) @ W + m_tgt. Its linear part (W) is what maps an edit delta back:
for delta transfer we use the linear part of the REVERSE map B_{i->j} (fitted independently, except
for orthogonal maps where B = A^{-1} exactly) and never re-add any bias.

Methods (nested where possible):
  A0 identity            W = I,           no translation
  A1 mean centering      W = I,           translation mu_j -> mu_i
  A2 scalar rescaling    W = s I,         s = RMS-norm ratio of centred states (pure rescaling)
  A3 diagonal affine     W = diag(w),     per-dimension least squares (ridge 1e-6 rel.)
  A4 orthogonal          W = c Q,         centred Procrustes + least-squares global scale
  A5 ridge linear        W full,          ridge, lambda by alignment-validation MSE
  A6 low-rank residual   W = I + L R,     ridge-RRR on (h_i - h_j), ranks 8..128, lambda by validation
Hyper-parameters are chosen only on alignment-validation documents.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..editors.rrr import RRRSolver
from ..geometry.metrics import procrustes

LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
LOWRANKS = [8, 16, 32, 64, 128]


@dataclass
class AffineMap:
    W: object  # None (identity), float, 1-D array (diag) or 2-D array
    m_src: np.ndarray
    m_tgt: np.ndarray
    name: str = ""
    info: dict = None

    def lin(self, D):
        D = np.asarray(D, np.float64)
        if self.W is None:
            return D
        if np.isscalar(self.W):
            return D * self.W
        W = np.asarray(self.W)
        return D * W if W.ndim == 1 else D @ W

    def __call__(self, H):
        return self.lin(np.asarray(H, np.float64) - self.m_src) + self.m_tgt


def _ridge(Xs, Xt, lam_rel):
    Xs_t = torch.as_tensor(Xs); Xt_t = torch.as_tensor(Xt)
    S = Xs_t.T @ Xs_t / len(Xs)
    lam = lam_rel * float(S.trace() / S.shape[0])
    return torch.linalg.solve(S + lam * torch.eye(S.shape[0], dtype=S.dtype), Xs_t.T @ Xt_t / len(Xs)).numpy()


def rel_mse(A: AffineMap, Hs, Ht):
    Ht = np.asarray(Ht, np.float64)
    return float(((A(Hs) - Ht) ** 2).sum() / ((Ht - Ht.mean(0)) ** 2).sum())


def fit_all(Hs_tr, Ht_tr, Hs_va, Ht_va, methods=("A0", "A1", "A2", "A3", "A4", "A5", "A6"), lowranks=LOWRANKS):
    """Fit maps from source states Hs (site j) to target states Ht (site i). Returns dict name->AffineMap."""
    Hs_tr = np.asarray(Hs_tr, np.float64); Ht_tr = np.asarray(Ht_tr, np.float64)
    ms, mt = Hs_tr.mean(0), Ht_tr.mean(0)
    A, B = Hs_tr - ms, Ht_tr - mt
    out = {}
    if "A0" in methods:
        out["A0"] = AffineMap(None, np.zeros_like(ms), np.zeros_like(mt), "A0")
    if "A1" in methods:
        out["A1"] = AffineMap(None, ms, mt, "A1")
    if "A2" in methods:
        s = float(np.sqrt((B ** 2).sum() / (A ** 2).sum()))
        out["A2"] = AffineMap(s, ms, mt, "A2", {"scale": s})
    if "A3" in methods:
        var = (A ** 2).mean(0)
        w = (A * B).mean(0) / (var + 1e-6 * var.mean())
        out["A3"] = AffineMap(w, ms, mt, "A3")
    if "A4" in methods:
        Q = procrustes(A, B)
        c = float(np.trace((A @ Q).T @ B) / (A ** 2).sum())
        out["A4"] = AffineMap(c * Q, ms, mt, "A4", {"scale": c, "Q": Q})
    if "A5" in methods:
        best = None
        for lam in LAMS:
            W = _ridge(A, B, lam)
            m = AffineMap(W, ms, mt, "A5", {"lam_rel": lam})
            e = rel_mse(m, Hs_va, Ht_va)
            if best is None or e < best[0]:
                best = (e, m)
        out["A5"] = best[1]
    if "A6" in methods:
        sol = RRRSolver(Hs_tr, Ht_tr)  # residual regression Y = Ht - Hs with its own centring
        best = {}
        for lam in LAMS:  # one SVD per lambda serves all ranks
            eds = sol.fit(lam, list(lowranks))
            for r, ed in eds.items():
                W = np.eye(A.shape[1]) + ed.left @ ed.right
                # z = h + (h - mx) L R + my  ==  (h - mx) W + (mx + my)
                m = AffineMap(W, ed.mx, ed.mx + ed.my, f"A6_r{r}", {"lam_rel": lam, "rank": r})
                e = rel_mse(m, Hs_va, Ht_va)
                if r not in best or e < best[r][0]:
                    best[r] = (e, m)
        for r in lowranks:
            out[f"A6_r{r}"] = best[r][1]
    return out


def reverse_of(name, fwd: AffineMap, rev_fitted: dict):
    """Linear reverse map for delta transfer. Orthogonal: exact inverse; others: independently fitted."""
    if name in ("A0", "A1"):
        return AffineMap(None, fwd.m_tgt, fwd.m_src, name + "_rev")
    if name == "A4":
        c, Q = fwd.info["scale"], fwd.info["Q"]
        return AffineMap(Q.T / c, fwd.m_tgt, fwd.m_src, "A4_rev")
    return rev_fitted[name]


def cycle_error(fwd: AffineMap, rev: AffineMap, Hs):
    Hs = np.asarray(Hs, np.float64)
    return float(np.linalg.norm(rev(fwd(Hs)) - Hs) / np.linalg.norm(Hs - Hs.mean(0)))
