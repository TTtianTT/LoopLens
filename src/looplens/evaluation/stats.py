"""Cluster (paired) bootstrap utilities.

Pattern adapted from ESEP (round27/lib11.py ``cluster_boot`` / round29/lib29.py ``boot2``):
resample independent clusters (scenes, template families or codebook worlds) with
replacement; a method difference is computed on the same resampled clusters (paired).
"""
from __future__ import annotations

import numpy as np

BOOT_N = 2000
BOOT_SEED = 3101


def _cluster_index(clusters):
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    return len(u), inv


def cluster_boot(values, clusters, n=BOOT_N, seed=BOOT_SEED, stat="mean"):
    """values: [N] or [N, M] per-sample scores (M parallel metrics). Returns (est, lo, hi) arrays.
    The estimate is the plain mean over samples; resampling is over clusters."""
    v = np.asarray(values, dtype=np.float64)
    squeeze = v.ndim == 1
    if squeeze:
        v = v[:, None]
    ok = ~np.isnan(v)
    vz = np.where(ok, v, 0.0)
    G, inv = _cluster_index(clusters)
    S = np.zeros((G, v.shape[1])); C = np.zeros((G, v.shape[1]))
    np.add.at(S, inv, vz); np.add.at(C, inv, ok.astype(float))
    rng = np.random.default_rng(seed)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=n).astype(np.float64)  # [n, G]
    num = W @ S
    den = W @ C
    boots = num / np.where(den > 0, den, np.nan)
    est = S.sum(0) / np.where(C.sum(0) > 0, C.sum(0), np.nan)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    if squeeze:
        return float(est[0]), float(lo[0]), float(hi[0])
    return est, lo, hi


def paired_diff(a, b, clusters, n=BOOT_N, seed=BOOT_SEED):
    """Mean(a - b) with paired cluster bootstrap CI."""
    return cluster_boot(np.asarray(a, float) - np.asarray(b, float), clusters, n, seed)


def fmt_ci(est, lo, hi, pct=True, nd=1):
    if est is None or (isinstance(est, float) and np.isnan(est)):
        return "NA"
    k = 100 if pct else 1
    return f"{est * k:.{nd}f} [{lo * k:.{nd}f}, {hi * k:.{nd}f}]"
