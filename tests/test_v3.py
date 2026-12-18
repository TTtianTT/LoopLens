"""Pilot v3 unit tests: control constructions, statistics, frozen-config hashing, binding worlds, table recompute."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.v3.controls import (check, cos, cov_dirs, iso_dirs, matched, norms, orth_unit, pca_subspace,  # noqa: E402
                                  seed_for, subspace_dirs, unit)
from looplens.v3.freeze import content_hash, verify  # noqa: E402
from looplens.v3.stats import boot_mean, paired, world_means  # noqa: E402


@pytest.fixture
def deltas():
    rng = np.random.default_rng(0)
    n, d = 500, 64
    dj = rng.normal(size=(n, d)) * rng.uniform(0.5, 3, size=(n, 1))
    di = 0.6 * dj + rng.normal(size=(n, d))
    return di, dj


def test_cosine_matched_construction_is_exact(deltas):
    di, dj = deltas
    u, c, nj = unit(dj), cos(di, dj), norms(dj)
    for R in (iso_dirs(len(dj), dj.shape[1], np.random.default_rng(1)),
              cov_dirs(len(dj), di - di.mean(0), np.random.default_rng(2))):
        v, frac = orth_unit(R, u)
        dd = matched(dj, c, v)
        ch = check(dd, dj, nj, c, v)
        assert ch["norm_err"] < 1e-12 and ch["cos_err"] < 1e-12 and ch["orth_err"] < 1e-12 and ch["unit_err"] < 1e-12
        assert (frac > 0.5).all()
    # C (norm-matched source) and the H flip keep norm and cosine; G keeps only the projection
    C = nj[:, None] * unit(di)
    G = (nj * c)[:, None] * u
    H = 2 * G - C
    assert check(C, dj, nj, c)["cos_err"] < 1e-12 and check(H, dj, nj, c)["norm_err"] < 1e-12
    assert np.allclose(((C - G) * u).sum(1), 0, atol=1e-9) and np.allclose(H - G, -(C - G))
    # alpha scales the norm only
    assert np.allclose(norms(matched(dj, c, orth_unit(iso_dirs(len(dj), dj.shape[1], np.random.default_rng(3)), u)[0],
                                     alpha=1.5)), 1.5 * nj)


def test_subspace_dirs_stay_in_span_and_pca_energy():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 40))  # rank 5
    P, k, e = pca_subspace(Z, energy=0.999)
    assert k == 5 and abs(e[-1] - 1) < 1e-12
    R = subspace_dirs(100, P, rng)
    assert np.allclose(R - R @ P @ P.T, 0, atol=1e-10)
    assert pca_subspace(Z, energy=0.999, kmax=3)[1] == 3


def test_seed_for_is_deterministic_and_distinct():
    a = np.random.default_rng(seed_for("confirm3", "weekday", "post", 1, 3, "E")).normal(size=4)
    b = np.random.default_rng(seed_for("confirm3", "weekday", "post", 1, 3, "E")).normal(size=4)
    c = np.random.default_rng(seed_for("confirm3", "weekday", "post", 1, 3, "J")).normal(size=4)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_world_means_average_directions_within_item_first():
    # world w1: item 0 has 4 directions (all success), item 1 has 1 direction (failure) -> world mean 0.5, not 0.8
    df = pd.DataFrame({"cond": "E", "domain": "x", "world": ["w1"] * 5, "item": [0, 0, 0, 0, 1], "success": [1, 1, 1, 1, 0]})
    wm = world_means(df, ["cond"])
    assert wm.success.iloc[0] == 0.5


def test_bootstrap_degenerate_and_paired_difference():
    wa = pd.DataFrame({"domain": ["a"] * 50 + ["b"] * 50, "world": range(100), "success": 0.8})
    wb = wa.assign(success=0.5)
    est, lo, hi, n = boot_mean(wa)
    assert est == lo == hi == pytest.approx(0.8) and n == 100
    r = paired(wa, wb)
    assert r["diff"] == pytest.approx(0.3) and r["lo"] == pytest.approx(0.3) and r["mean_a"] == pytest.approx(0.8)
    rng = np.random.default_rng(5)
    wc = wa.assign(success=rng.uniform(size=100))
    r2 = paired(wc, wb)
    assert r2["lo"] < r2["diff"] < r2["hi"] and r2["n_worlds"] == 100


def test_freeze_content_hash_detects_edits(tmp_path):
    cfg = {"a": 1, "artifacts_sha256": {}, "code_sha256": {}}
    cfg["sha256_of_content"] = content_hash(cfg)
    assert verify(cfg)
    bad = dict(cfg, a=2)
    with pytest.raises(AssertionError):
        verify(bad)


def test_frozen_confirm_config_hash():
    p = ROOT / "configs/pilot_v3_confirm.json"
    if not p.exists():
        pytest.skip("no frozen config")
    cfg = json.loads(p.read_text())
    assert cfg["sha256_of_content"] == content_hash(cfg)
    assert cfg["stage16"]["primary_scalar"] == "S3_example_norm"


def test_binding_worlds_deterministic_and_balanced():
    from looplens.v3.binding import make_world, moved
    w1, w2 = make_world("B2", 4, "bconfirm3", 7), make_world("B2", 4, "bconfirm3", 7)
    assert w1 == w2
    assert len(set(w1["entities"])) == 4 and sorted(w1["assign"].values()) == sorted(set(w1["assign"].values()))
    q = w1["entities"][0]
    new, b = moved(w1, q, 1)
    assert new[q] == b != w1["assign"][q] and sorted(new.values()) == sorted(w1["assign"].values())
    assert sum(new[e] != w1["assign"][e] for e in w1["entities"]) == 2


@pytest.mark.parametrize("setname", ["explore", "confirm"])
def test_stage14_table_recomputes_from_per_world_file(setname):
    d = ROOT / f"results/pilot_v3/stage14/{setname}"
    if not (d / "cosine_matched_per_world.parquet").exists():
        pytest.skip("no results")
    pw = pd.read_parquet(d / "cosine_matched_per_world.parquet")
    T = pd.read_csv(d / "cosine_matched_controls.csv")
    for _, r in T.sample(min(20, len(T)), random_state=0).iterrows():
        x = pw[(pw.group == r.group) & (pw.domain == r.domain) & (pw.pair == r.pair) & (pw.cond == r.cond)]
        assert x.success.mean() == pytest.approx(r.success, abs=1e-9)
