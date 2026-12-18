"""Low-rank affine residual editors  E(h) = h + (h - mx) L R + my  with rank(L R) <= r.

Closed-form reduced-rank ridge regression of the residual Y = h_target - h_source on X = h_source:

    minimise  ||Yc - Xc B||_F^2 + n*lam*||B||_F^2   s.t. rank(B) <= r
    with Xc, Yc centred (so the bias b = my - mx B is unpenalised).

Substituting C = (S + lam I)^{1/2} B, S = Xc^T Xc / n, turns the objective into
||C - (S + lam I)^{-1/2} Sxy||_F^2 + const, so by Eckart-Young the optimum is the rank-r SVD
truncation of A = (S + lam I)^{-1/2} Sxy and B_r = (S + lam I)^{-1/2} U_r S_r V_r^T.
This is the exact reduced-rank ridge solution (Mukherjee & Zhu 2011); it is NOT the same as
truncating the SVD of the full ridge coefficient matrix, which is only optimal when S ∝ I.
Formulation adapted from ESEP `canonical_write_reachability_v1/fit.py` (branch cc/paper-v7.2.1,
commit 2c0ef278); verified against brute-force optimisation in tests/test_rrr.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Editor:
    left: np.ndarray   # [d, r]
    right: np.ndarray  # [r, d]
    mx: np.ndarray     # [d]
    my: np.ndarray     # [d]
    rank: int
    lam_rel: float

    @property
    def bias(self):  # E(h) = h + h L R + bias
        return self.my - (self.mx @ self.left) @ self.right

    def delta(self, H):
        H = np.asarray(H, np.float64)
        return ((H - self.mx) @ self.left) @ self.right + self.my

    def linear_delta(self, D):
        """Linear part only (no bias) applied to a displacement D."""
        return (np.asarray(D, np.float64) @ self.left) @ self.right

    def __call__(self, H):
        return np.asarray(H, np.float64) + self.delta(H)


class RRRSolver:
    def __init__(self, Xs, Xt=None, Y=None):
        """Xs: [n, d] source states; either Xt (target states) or Y (residual) given."""
        X = torch.as_tensor(np.asarray(Xs), dtype=torch.float64)
        Yr = torch.as_tensor(np.asarray(Y if Y is not None else np.asarray(Xt) - np.asarray(Xs)), dtype=torch.float64)
        self.n, self.d = X.shape
        self.mx, self.my = X.mean(0), Yr.mean(0)
        Xc, Yc = X - self.mx, Yr - self.my
        self.S = Xc.T @ Xc / self.n
        self.Sxy = Xc.T @ Yc / self.n
        self.evals, self.evecs = torch.linalg.eigh(self.S)
        self.evals = self.evals.clamp(min=0)
        self.tr = float(self.S.trace() / self.d)

    def fit(self, lam_rel: float, ranks):
        lam = lam_rel * self.tr
        invsqrt = (self.evecs * (self.evals + lam).rsqrt()) @ self.evecs.T
        A = invsqrt @ self.Sxy
        U, s, Vh = torch.linalg.svd(A, full_matrices=False)
        out = {}
        for r in ranks:
            if r == 0:
                left = torch.zeros(self.d, 0, dtype=torch.float64); right = torch.zeros(0, self.d, dtype=torch.float64)
            else:
                left = (invsqrt @ U[:, :r]) * s[:r]
                right = Vh[:r]
            out[r] = Editor(left.numpy(), right.numpy(), self.mx.numpy(), self.my.numpy(), r, lam_rel)
        return out


LAM_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def fit_select(Xs_tr, Xt_tr, Xs_va, Xt_va, ranks, lam_grid=LAM_GRID):
    """Per rank, choose lam_rel by validation MSE of the predicted target state (no target-loop data)."""
    sol = RRRSolver(Xs_tr, Xt_tr)
    best = {}
    Yva = np.asarray(Xt_va) - np.asarray(Xs_va)
    for lam in lam_grid:
        eds = sol.fit(lam, ranks)
        for r, e in eds.items():
            mse = float(np.mean((e.delta(Xs_va) - Yva) ** 2))
            if r not in best or mse < best[r][0]:
                best[r] = (mse, e)
    return {r: v[1] for r, v in best.items()}, {r: v[0] for r, v in best.items()}


def naive_truncated_ridge(Xs, Xt, lam_rel, r):
    """For tests only: full ridge then SVD-truncate the coefficient matrix (not RRR in general)."""
    sol = RRRSolver(Xs, Xt)
    lam = lam_rel * sol.tr
    B = torch.linalg.solve(sol.S + lam * torch.eye(sol.d, dtype=torch.float64), sol.Sxy)
    U, s, Vh = torch.linalg.svd(B, full_matrices=False)
    return Editor(((U[:, :r]) * s[:r]).numpy(), Vh[:r].numpy(), sol.mx.numpy(), sol.my.numpy(), r, lam_rel)


def objective(ed: Editor, Xs, Xt, lam_rel):
    Xs, Xt = np.asarray(Xs, np.float64), np.asarray(Xt, np.float64)
    n, d = Xs.shape
    Xc = Xs - Xs.mean(0)
    S = Xc.T @ Xc / n
    lam = lam_rel * np.trace(S) / d
    B = ed.left @ ed.right
    resid = (Xt - Xs) - ed.delta(Xs)
    return float((resid ** 2).sum() / n + lam * (B ** 2).sum())
