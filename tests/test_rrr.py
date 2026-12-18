"""Numerical verification of the closed-form ridge-RRR editor."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looplens.editors.rrr import RRRSolver, naive_truncated_ridge, objective  # noqa: E402


def problem(n=200, d=12, seed=0, aniso=True):
    rng = np.random.default_rng(seed)
    scales = np.logspace(0, 1.5, d) if aniso else np.ones(d)
    Xs = rng.normal(size=(n, d)) * scales + rng.normal(size=d) * 3
    B = rng.normal(size=(d, 3)) @ rng.normal(size=(3, d)) * 0.3
    Xt = Xs + (Xs - Xs.mean(0)) @ B + rng.normal(size=d) + 0.5 * rng.normal(size=(n, d))
    return Xs, Xt


def brute_force(Xs, Xt, lam_rel, r, steps=4000, restarts=3):
    Xs_t = torch.tensor(Xs); Y = torch.tensor(Xt - Xs)
    n, d = Xs.shape
    Xc = Xs_t - Xs_t.mean(0)
    lam = lam_rel * float((Xc.T @ Xc / n).trace() / d)
    best = np.inf
    for s in range(restarts):
        g = torch.Generator().manual_seed(s)
        L = (torch.randn(d, r, generator=g, dtype=torch.float64) * 0.1).requires_grad_()
        R = (torch.randn(r, d, generator=g, dtype=torch.float64) * 0.1).requires_grad_()
        b = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([L, R, b], max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            B = L @ R
            loss = ((Y - (Xc @ B + b)) ** 2).sum() / n + lam * (B ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        best = min(best, float(closure()))
    return best


def test_rank_constraint_and_optimality():
    Xs, Xt = problem()
    sol = RRRSolver(Xs, Xt)
    for lam_rel in [1e-3, 0.1]:
        eds = sol.fit(lam_rel, [1, 2, 4])
        for r, ed in eds.items():
            B = ed.left @ ed.right
            sv = np.linalg.svd(B, compute_uv=False)
            assert (sv > sv[0] * 1e-9).sum() <= r
            obj = objective(ed, Xs, Xt, lam_rel)
            bf = brute_force(Xs, Xt, lam_rel, r)
            assert obj <= bf + 1e-6 * abs(bf), (r, obj, bf)
            naive = objective(naive_truncated_ridge(Xs, Xt, lam_rel, r), Xs, Xt, lam_rel)
            assert obj <= naive + 1e-9
    # with anisotropic X, naive truncation is strictly worse for some rank
    eds = sol.fit(1e-3, [1])
    assert objective(eds[1], Xs, Xt, 1e-3) < objective(naive_truncated_ridge(Xs, Xt, 1e-3, 1), Xs, Xt, 1e-3) - 1e-6


def test_full_rank_equals_ridge_and_bias():
    Xs, Xt = problem(d=8)
    sol = RRRSolver(Xs, Xt)
    ed = sol.fit(1e-2, [8])[8]
    full = naive_truncated_ridge(Xs, Xt, 1e-2, 8)
    assert np.allclose(ed.left @ ed.right, full.left @ full.right, atol=1e-9)
    # residual has zero mean on training data (unpenalised bias)
    resid = (Xt - Xs) - ed.delta(Xs)
    assert np.allclose(resid.mean(0), 0, atol=1e-9)
    # E(h) = h + h L R + bias form is equivalent
    assert np.allclose(ed(Xs), Xs + Xs @ ed.left @ ed.right + ed.bias, atol=1e-9)
