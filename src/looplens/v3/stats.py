"""Pilot v3 statistics: world-level aggregation and domain-stratified paired world bootstrap.

Unit of resampling = world. Random directions are averaged within item, items within world, before any bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

B = 2000
SEED = 3101


def world_means(df, keys, value="success", item_cols=("world", "item")):
    """Average runs -> item (over random directions k) -> world. keys: grouping columns kept (e.g. cond, src, tgt)."""
    keys = list(keys)
    it = df.groupby(keys + ["domain"] + list(item_cols), observed=True)[value].mean().reset_index()
    return it.groupby(keys + ["domain", "world"], observed=True)[value].mean().reset_index()


def _boot_idx(n, rng, b=B):
    return rng.integers(0, n, size=(b, n))


def boot_mean(wm, value="success", b=B, seed=SEED):
    """wm: one row per (domain, world). Stratified bootstrap of the pooled world mean."""
    rng = np.random.default_rng(seed)
    est = wm[value].mean()
    reps = np.zeros(b)
    tot = 0
    for _, g in wm.groupby("domain", observed=True):
        x = g[value].to_numpy()
        reps += x[_boot_idx(len(x), rng, b)].sum(1)
        tot += len(x)
    reps /= tot
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return est, lo, hi, tot


def paired(wa, wb, value="success", b=B, seed=SEED):
    """Paired difference a - b over worlds present in both (columns domain, world, value)."""
    m = wa.merge(wb, on=["domain", "world"], suffixes=("_a", "_b"))
    m["diff"] = m[f"{value}_a"] - m[f"{value}_b"]
    est, lo, hi, n = boot_mean(m[["domain", "world", "diff"]], "diff", b, seed)
    ref = m[f"{value}_b"].mean()
    return {"mean_a": m[f"{value}_a"].mean(), "mean_b": ref, "diff": est, "lo": lo, "hi": hi, "n_worlds": n,
            "rel": est / ref if ref else np.nan}


def ci_table(wm, cond_col, contrasts, by=(), value="success", b=B, seed=SEED):
    """wm: world means with column cond_col. contrasts: list of (a, b). by: extra grouping columns (pooled if empty)."""
    rows = []
    groups = [((), wm)] if not by else wm.groupby(list(by), observed=True)
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for a, bb in contrasts:
            wa = g[g[cond_col] == a].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
            wb = g[g[cond_col] == bb].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
            if len(wa) == 0 or len(wb) == 0:
                continue
            r = paired(wa, wb, value, b, seed)
            rows.append({**dict(zip(by, key)), "a": a, "b": bb, **r})
    return pd.DataFrame(rows)
