"""Pilot v4 Stage 24: Ouro-2.6B confirmation of the Stage 20 radial controls (post site, weekday + month).

  v4_o26.py prep               # hook audit, confirm4 clean states (post), N1 alpha on edtrain 192-239 (validation)
  v4_o26.py explore DOMAIN [N] # o26test 0..N-1 (default 64; v3 Stage 19 worlds)
  v4_o26.py confirm DOMAIN     # confirm4 0-299 with the frozen config

Conditions per pair: A (target patch), C (= v3 C7, norm-matched source delta), C4 (raw source delta), E (8; v3),
H (flip), F_cm (wrong class, same world), I_cm (same class, other world), R1 (8; Stage 20 double-matched isotropic),
R4 (p - r), N0 (native editor at the target loop), N1 (N0 x validation alpha), C3 (source editor transplant),
S3 (C3 x |h_j| / |h_i|). Editors: v3 2.6B editors (rank N-1, fit on edtrain 0-191).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.v2.core import build_world_items, code_token_ids, editor_delta, run_arrays, score_codebook, worlds_hash  # noqa: E402
from looplens.v3.controls import EPS, cos, iso_dirs, matched, norms, orth_unit, seed_for, unit  # noqa: E402
from looplens.v4.radial import double_matched, matching_summary, span_basis, split_S  # noqa: E402
from looplens.v4.runner import Runner4  # noqa: E402

O26, O26REV = "ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd"
DOMS = ["weekday", "month"]
POST = [f"it{t}_post" for t in (1, 2, 3, 4)]
PAIRS = [(1, 3), (3, 1), (2, 3)]
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
C19 = ROOT / "cache/pilot_v3/stage19"
CACHE = ROOT / "cache/pilot_v4/o26"
OUT = ROOT / "results/pilot_v4/runs"
N_DIR = 8


def adapter():
    from looplens.models.ouro_adapter import OuroAdapter
    return OuroAdapter(model_id=O26, revision=O26REV)


def env(ad):
    from looplens.models.ouro_adapter import environment_record
    e = environment_record(ad)
    e["model_id"], e["model_revision"] = ad.model_id, ad.revision
    return e


def select_alpha(df):
    """v2 rule: highest mean success; ties within 0.5 pp -> alpha closest to 1 on a log scale."""
    m = df.groupby("alpha").success.mean().reset_index()
    best = m.success.max()
    cand = m[m.success >= best - 0.005].copy()
    cand["dist"] = np.abs(np.log(cand.alpha))
    a = float(cand.sort_values("dist").alpha.iloc[0])
    return a, float(m[m.alpha == a].success.iloc[0]), float(m[m.alpha == 1.0].success.iloc[0])


def prep():
    from v3_stage19 import hook_audit
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    ad = adapter()
    cid = code_token_ids(ad.tok)
    info = {"T": ad.T, "L": ad.L, "d": ad.d, "hook_audit": hook_audit(ad, cid), "sets": {}, "alpha": {}}
    assert ad.T == 4 and ad.L == 48
    for d in DOMS:
        items, worlds = build_world_items(ad.tok, d, "T2", "confirm4", range(300))
        n = len(items)
        cl, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=POST,
                              capture_pos=np.array([[it["qpos"]] for it in items]), batch_size=512)
        np.savez(CACHE / f"o26_confirm4_{d}.npz", logits=cl, **{s: caps[s][:, 0] for s in POST})
        sc = score_codebook(items, np.arange(n), cl, cl)
        info["sets"][f"confirm4_{d}"] = {"n_items": n, "n_valid": int(sum(it["valid_pair"] for it in items)),
                                         "clean_acc": float(sc["retain_source"].mean()), "eligible": float(sc["eligible"].mean()),
                                         "worlds_hash": worlds_hash(worlds)}
        print(d, info["sets"][f"confirm4_{d}"], flush=True)
        # N1: native editor x alpha on validation worlds edtrain 192-239 (no confirmation data)
        items, _ = build_world_items(ad.tok, d, "T2", "edtrain", range(240))
        z = np.load(C19 / f"o26_edtrain_{d}.npz")
        eds = torch.load(C19 / f"o26_fit_{d}.pt", weights_only=False)
        val = np.array([i for i, it in enumerate(items) if it["valid_pair"] and it["k"] >= 192])
        rows = []
        for j in sorted({p[1] for p in PAIRS}):
            sj = f"it{j}_post"
            Hj = z[sj][val].astype(np.float64)
            N0 = editor_delta(eds[sj], Hj)
            idx = np.concatenate([val] * len(ALPHAS))
            V = np.concatenate([Hj + a * N0 for a in ALPHAS]).astype(np.float32)
            lg, _ = run_arrays(ad, items, idx, [sj] * len(idx), values=V, code_ids=cid, batch_size=1024)
            s = score_codebook(items, idx, lg, z["logits"])
            df = pd.DataFrame({"alpha": np.repeat(ALPHAS, len(val)), "success": s["success"]})
            a, sa, s1 = select_alpha(df)
            info["alpha"][f"{d}|{j}"] = {"alpha": a, "val_success": sa, "val_success_alpha1": s1, "n_val_items": int(len(val))}
            rows += [{"domain": d, "tgt": j, **r} for r in df.groupby("alpha").success.mean().reset_index().to_dict("records")]
            print(d, j, info["alpha"][f"{d}|{j}"], flush=True)
        pd.DataFrame(rows).to_csv(CACHE / f"o26_alpha_grid_{d}.csv", index=False)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=env(ad))
    (CACHE / "o26_prep_info.json").write_text(json.dumps(info, indent=1, default=str))


def run(mode, d, nw):
    from v3_codebook import Ctx
    t0 = time.time()
    cfg = None
    if mode == "confirm":
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v4_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage24"]["domains"]
    ns, ks = ("o26test", range(nw)) if mode == "explore" else ("confirm4", range(300))
    ad = adapter()
    assert ad.T == 4 and ad.L == 48
    cid = code_token_ids(ad.tok)
    items, worlds = build_world_items(ad.tok, d, "T2", ns, list(ks))
    z = np.load((C19 / f"o26_o26test_{d}.npz") if ns == "o26test" else (CACHE / f"o26_confirm4_{d}.npz"))
    n = len(items)
    cl = z["logits"][:n]
    S = {s: z[s][:n].astype(np.float64) for s in POST}
    sm = np.arange(0, n, max(1, n // 64))
    lg, _ = run_arrays(ad, items, sm, [""] * len(sm), code_ids=cid)
    dev = float(np.abs(lg - cl[sm]).max())
    assert dev < 0.5 and (lg.argmax(1) == cl[sm].argmax(1)).all(), dev
    alpha = json.loads((CACHE / "o26_prep_info.json").read_text())["alpha"]
    if cfg is not None:
        assert {k: v["alpha"] for k, v in alpha.items()} == cfg["stage24"]["n1_alpha"]
    eds = torch.load(C19 / f"o26_fit_{d}.pt", weights_only=False)
    cx = Ctx(d, items, S, ns)
    tag = f"{mode}_{ns}_{d}_s24"
    clean = score_codebook(items, np.arange(n), cl, cl)
    pd.DataFrame([{"item": i, "world": it["world_id"], "k": it["k"], "query": it["query"], "valid_pair": it["valid_pair"],
                   "eligible": bool(clean["eligible"][i])} for i, it in enumerate(items)]).to_parquet(OUT / f"{tag}_items.parquet")
    R = Runner4(ad, items, cid, cl, OUT, tag)
    for (i, j) in PAIRS:
        si, sj = f"it{i}_post", f"it{j}_post"
        Hi, Hip, Hj, Hjp = cx.H("post", i), cx.H("post", i, True), cx.H("post", j), cx.H("post", j, True)
        di, t = Hip - Hi, Hjp - Hj
        _, _, sin = span_basis(Hj, t)
        ok = (norms(di) > EPS) & (norms(t) > EPS) & (sin > 1e-6)
        idx, di, t, Hj, Hi = cx.valid[ok], di[ok], t[ok], Hj[ok], Hi[ok]
        nn, dim = len(idx), t.shape[1]
        q1, q2, _ = span_basis(Hj, t)
        u, nt, c = unit(t), norms(t), cos(di, t)
        s = nt[:, None] * unit(di)
        p, r = split_S(s, q1, q2)
        meta = lambda cond: {"stage": 24, "cond": cond, "src": i, "tgt": j, "group": "post", "site": sj}  # noqa: E731
        base = {"n": nn, "n_excluded": int((~ok).sum())}

        def add(cond, delta, k=0):
            R.add(meta(cond), idx, Hj, delta, t, k, chk={**base, **matching_summary(Hj, t, s, delta)})

        add("A_target", t)
        add("C_nm_src", s)
        add("C4_src_oracle", di)
        add("H_flip_perp", 2 * (nt * c)[:, None] * u - s)
        add("R4_reflect", p - r)
        for cond, dd in (("F_wrong_class_cm", cx.S[si][cx.alt[ok]] - Hi), ("I_other_world_cm", cx.S[si][cx.wwp[ok]] - cx.S[si][cx.ww[ok]])):
            v, _ = orth_unit(dd, u)
            add(cond, matched(t, c, v))
        N0 = editor_delta(eds[sj], Hj)
        add("N0_native", N0)
        add("N1_native_val_alpha", alpha[f"{d}|{j}"]["alpha"] * N0)
        C3 = editor_delta(eds[si], Hi)
        add("C3_pred_transplant", C3)
        add("S3_example_norm", (norms(Hj) / norms(Hi))[:, None] * C3)
        rng = np.random.default_rng(seed_for(ns, d, "o26", i, j, "E"))
        rng1 = np.random.default_rng(seed_for(ns, d, "o26", i, j, "R1"))
        for k in range(N_DIR):
            v, _ = orth_unit(iso_dirs(nn, dim, rng), u)
            add("E_cos_random", matched(t, c, v), k)
            add("R1_iso_dm", double_matched(p, norms(r), iso_dirs(nn, dim, rng1), q1, q2), k)
        print(f"  s24 {d} L{i}->L{j}: n={nn}, queued {len(R.blocks)} blocks", flush=True)
    R.save()
    info = {"mode": mode, "domain": d, "namespace": ns, "n_worlds": len(ks), "n_items": n, "cache_max_logit_dev": dev,
            "clean_acc": float(clean["retain_source"].mean()), "eligible": float(clean["eligible"].mean()),
            "worlds_hash": worlds_hash(worlds), "n_runs": R.n_runs, "inference_sec": R.t_inf, "sec": time.time() - t0,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "env": env(ad),
            "config_sha256": (cfg or {}).get("sha256_of_content"), "alpha": alpha}
    (OUT / f"{tag}_info.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", round(info["sec"]), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "prep":
        prep()
    else:
        run(m, sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 64)
