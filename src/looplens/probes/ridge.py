"""Closed-form multi-output ridge classifier (one-vs-rest ±1 targets, unpenalised intercept),
equivalent to sklearn.RidgeClassifier, with all alphas solved from one SVD.

Preprocessing modes (all statistics from TRAINING rows only):
  raw       A  x
  src_std   B  (x - mu_src) / sd_src            (source stats also applied to target: direct)
  tgt_ctr   C  x - mu_tgt + mu_src -> same W as raw (unlabeled target calibration)
  tgt_std   D  (x - mu_tgt) / sd_tgt, W fitted on (x - mu_src)/sd_src (unlabeled target calibration)
  l2        E  x / ||x||                        (direct)
"""
from __future__ import annotations

import numpy as np
import torch

PREPROCS = ["raw", "src_std", "tgt_ctr", "tgt_std", "l2"]
CALIBRATION = {"raw": "direct", "src_std": "direct", "l2": "direct",
               "tgt_ctr": "unlabeled-target", "tgt_std": "unlabeled-target"}
FIT_KIND = {"raw": "raw", "tgt_ctr": "raw", "src_std": "std", "tgt_std": "std", "l2": "l2"}
ALPHAS_REL = np.logspace(-4, 2, 13)  # relative to mean eigenvalue of the centred Gram


def stats(X):
    mu = X.mean(0)
    sd = X.std(0) + 1e-6 * (X.std(0).mean() + 1e-12)
    return mu, sd


def fit_transform(kind, X, mu, sd):
    if kind == "raw":
        return X
    if kind == "std":
        return (X - mu) / sd
    if kind == "l2":
        return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-8)
    raise ValueError(kind)


def test_transform(pre, Xt, src_stats, tgt_stats):
    mu_s, sd_s = src_stats
    mu_t, sd_t = tgt_stats
    if pre == "raw":
        return Xt
    if pre == "src_std":
        return (Xt - mu_s) / sd_s
    if pre == "tgt_ctr":
        return Xt - mu_t + mu_s
    if pre == "tgt_std":
        return (Xt - mu_t) / sd_t
    if pre == "l2":
        return Xt / np.linalg.norm(Xt, axis=1, keepdims=True).clip(1e-8)
    raise ValueError(pre)


class RidgeOVR:
    """Fit once (SVD), then pick alpha on validation data."""

    def __init__(self, X, y, n_classes):
        X = torch.as_tensor(X, dtype=torch.float64)
        self.xm = X.mean(0)
        Y = -torch.ones(len(y), n_classes, dtype=torch.float64)
        Y[torch.arange(len(y)), torch.as_tensor(y)] = 1.0
        self.ym = Y.mean(0)
        Xc = X - self.xm
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        self.U, self.S, self.Vh = U, S, Vh
        self.UtY = U.T @ (Y - self.ym)
        self.scale = float((S ** 2).sum() / X.shape[1])  # mean eigenvalue of Xc^T Xc
        self.n_classes = n_classes
        self.alpha = None
        self.W = None

    def coef(self, alpha_rel):
        a = alpha_rel * self.scale
        d = self.S / (self.S ** 2 + a)
        return self.Vh.T @ (d.unsqueeze(1) * self.UtY)

    def decision(self, X, W=None):
        W = self.W if W is None else W
        X = torch.as_tensor(X, dtype=torch.float64)
        return ((X - self.xm) @ W + self.ym).numpy()

    def select(self, Xv, yv, alphas=ALPHAS_REL):
        best = None
        for a in alphas:
            W = self.coef(a)
            acc = float((self.decision(Xv, W).argmax(1) == np.asarray(yv)).mean())
            if best is None or acc > best[0] + 1e-12:
                best = (acc, a, W)
        self.val_acc, self.alpha, self.W = best
        return self

    def predict(self, X):
        return self.decision(X).argmax(1)


def macro_f1(y, p, n_classes):
    y, p = np.asarray(y), np.asarray(p)
    f = []
    for c in range(n_classes):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))
