"""Pilot v2: unit tests for the v2 scoring/editor helpers, and recomputation checks for the committed v2 tables.

The recomputation tests are skipped when the corresponding result files are absent (fresh clone before running v2)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.evaluation.stats import cluster_boot, paired_diff  # noqa: E402
from looplens.v2.core import editor_delta, apply_editor, rowcos, score_codebook  # noqa: E402

R2 = ROOT / "results/pilot_v2"


def _items():
    # two worlds' worth of a 3-code toy table; item 0 <-> item 1 are counterfactual partners
    tab = ["AA", "BB", "CC"]
    return [dict(table=tab, code="AA", target_code="BB", partner=1), dict(table=tab, code="BB", target_code="AA", partner=0)]


def test_score_codebook_toy():
    items = _items()
    vocab = ["AA", "BB", "CC", "DD"]
    clean = np.array([[5, 1, 0, 9], [1, 5, 0, 9]], float)        # DD is outside the table: ignored by argmax
    edited = np.array([[1, 4, 0, 9], [1, 5, 2, 9]], float)
    s = score_codebook(items, [0, 1], edited, clean, vocab=vocab)
    assert s["success"].tolist() == [True, False]
    assert s["retain_source"].tolist() == [False, True]
    assert s["eligible"].all()
    np.testing.assert_allclose(s["margin"], [4 - 1, 1 - 5])
    np.testing.assert_allclose(s["margin_change"], [(4 - 1) - (1 - 5), (1 - 5) - (1 - 5)])


def test_editor_delta_consistent():
    rng = np.random.default_rng(0)
    d, r = 6, 2
    ed = dict(mx=rng.normal(size=d), my=rng.normal(size=d), left=rng.normal(size=(d, r)), right=rng.normal(size=(r, d)))
    H = rng.normal(size=(4, d))
    np.testing.assert_allclose(apply_editor(ed, H) - H, editor_delta(ed, H))
    np.testing.assert_allclose(rowcos(H, 2 * H), np.ones(4))


@pytest.mark.skipif(not (R2 / "delta_transplant_per_world.parquet").exists(), reason="Stage 8 not run")
def test_stage8_results_recompute_from_per_world():
    pw = pd.read_parquet(R2 / "delta_transplant_per_world.parquet")
    res = pd.read_csv(R2 / "delta_transplant_results.csv")
    key = ["world_set", "domain", "group", "cond", "src_loop", "tgt_loop"]
    g = pw.groupby(key)
    rec = pd.DataFrame({"success_pw": g.apply(lambda x: (x.success * x.n).sum() / x.n.sum(), include_groups=False),
                        "n_pw": g.n.sum(), "delta_norm_pw": g.apply(lambda x: (x.delta_norm * x.n).sum() / x.n.sum(), include_groups=False)})
    m = res.set_index(key).join(rec, how="inner")
    assert len(m) == len(res)
    np.testing.assert_allclose(m.success, m.success_pw, atol=1e-9)
    assert (m.n == m.n_pw).all()
    np.testing.assert_allclose(m.delta_norm, m.delta_norm_pw, rtol=1e-5)
    # one CI end to end: pooled-over-pairs C3 − C2, weekday post, confirmation worlds
    con = pd.read_csv(R2 / "delta_transplant_paired_ci.csv")
    row = con[(con.world_set == "v2_confirm") & (con.domain == "weekday") & (con.group == "post") & (con.pair == "pooled_6_pairs")
              & (con.contrast == "C3_pred_transplant − C2_direct")].iloc[0]
    x = pw[(pw.world_set == "v2_confirm") & (pw.domain == "weekday") & (pw.group == "post") & (pw.src_loop != pw.tgt_loop)]
    a = x[x.cond == "C3_pred_transplant"].groupby("world").success.mean()
    b = x[x.cond == "C2_direct"].groupby("world").success.mean().reindex(a.index)
    e, lo, hi = cluster_boot((a - b).values, a.index.values)
    np.testing.assert_allclose([e, lo, hi], [row["diff"], row.lo, row.hi], atol=1e-9)


@pytest.mark.skipif(not (R2 / "stage7/v1_caseB_reproduction.csv").exists(), reason="Stage 7 not run")
def test_stage7_reproduces_v1_count():
    m1 = pd.read_csv(R2 / "stage7/v1_caseB_reproduction.csv")
    assert len(m1) == 72 and int(m1.caseB_v1.sum()) == 13


@pytest.mark.skipif(not (R2 / "stage13/shared_editor_results.csv").exists(), reason="Stage 13 not run")
def test_stage13_recompute():
    R = pd.read_csv(R2 / "stage13/shared_editor_results.csv")
    for f in sorted((R2 / "stage13").glob("runs_test_*.parquet")):
        df = pd.read_parquet(f)
        d = df.domain.iloc[0]
        for (m, t), x in df.groupby(["method", "loop"]):
            v = R[(R.domain == d) & (R.method == m) & (R.loop.astype(str) == str(t))].success.iloc[0]
            assert abs(x.success.mean() - v) < 1e-9


@pytest.mark.skipif(not (ROOT / "configs/pilot_v2_stage8.json").exists(), reason="config not frozen")
def test_frozen_config_hash():
    import hashlib
    cfg = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text())
    body = {k: v for k, v in cfg.items() if k != "sha256_of_content"}
    h = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    assert h == cfg["sha256_of_content"]  # config unchanged since it was frozen (before the confirmation run)
