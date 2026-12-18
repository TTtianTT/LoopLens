"""Pilot v3 Stage 19 (P2): cross-model evidence. Exploratory / reference only.

  v3_stage19.py o26prep  (GPU) Ouro-2.6B@1ed0425: hook audit; clean pass + post-norm query states on edtrain 0-239 and
                               o26test 0-149 (weekday, month)
  v3_stage19.py o26fit   (CPU) ridge-RRR editors, rank N-1, per loop at post-norm (fit edtrain 0-191, lambda on 192-239)
  v3_stage19.py o26run   (GPU) o26test 0-149, pairs L1->L3, L3->L1, L2->L3: C1 C2 C3 C4 C5 C7 E(8) S3 (frozen primary scalar)
  v3_stage19.py qwen     (GPU) Qwen2.5-1.5B (v2 Stage 12 cache, weekday test 0-299): C1 C4 C5 C7 E(8) at the valid targets
  v3_stage19.py analyze  (CPU) tables + figure
Settings were frozen in configs/pilot_v3_confirm.json["stage19"] before this code was written; nothing here is tuned
on o26test.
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
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v2.core import build_world_items, code_token_ids, editor_delta, run_arrays, score_codebook  # noqa: E402
from looplens.v3.controls import EPS, check, cos, iso_dirs, matched, norms, orth_unit, seed_for, unit  # noqa: E402

O26, O26REV = "ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd"
DOMS = ["weekday", "month"]
POST = [f"it{t}_post" for t in (1, 2, 3, 4)]
PAIRS = [(1, 3), (3, 1), (2, 3)]
N_E = 8
CACHE = ROOT / "cache/pilot_v3/stage19"
OUT = ROOT / "results/pilot_v3/stage19"
SETS = {"edtrain": range(240), "o26test": range(150)}


def env(ad):
    from looplens.models.ouro_adapter import environment_record
    e = environment_record(ad)
    e["model_id"], e["model_revision"] = ad.model_id, ad.revision
    return e


def hook_audit(ad, cid):
    """Identity patch = clean logits; instrumented captures/logits = independent reference loop; every hook T times."""
    from looplens.models.loop_hooks import Capture, Intervention, parse_site
    items, _ = build_world_items(ad.tok, "weekday", "T2", "o26test", [0, 1])
    batch = ad.collate([it["ids"] for it in items[:8]])
    qpos = torch.tensor([it["qpos"] for it in items[:8]])
    cap = Capture([parse_site(s) for s in POST], qpos[:, None])
    r0 = ad.forward(batch, capture=cap)
    ref_logits, rec = ad.reference_forward(batch, record_sites=[(t, "post") for t in (1, 2, 3, 4)])
    lp = batch.last_pos
    ref_last = ref_logits[torch.arange(len(lp)), lp]
    out = {"hook_counts_ok": bool(r0["counts"]["ok"]), "n_layers_hooked": len([k for k in r0["counts"]["counts"] if k != "post"]),
           "max_abs_logit_instrumented_vs_reference": float((r0["logits"] - ref_last).abs().max()),
           "same_argmax_instrumented_vs_reference": bool((r0["logits"].argmax(1) == ref_last.argmax(1)).all())}
    dev = []
    for t in (1, 2, 3, 4):
        refq = rec[(t, "post")][torch.arange(len(qpos)), qpos]
        dev.append(float((r0["captures"][f"it{t}_post"][:, 0].float() - refq).abs().max()))
    out["max_abs_capture_vs_reference_post"] = dev
    ivs = [Intervention(parse_site("it3_post"), torch.arange(8), qpos, "replace", value=r0["captures"]["it3_post"][:, 0].float())]
    r1 = ad.forward(batch, interventions=ivs)
    out["identity_patch_max_abs_logit_dev"] = float((r1["logits"] - r0["logits"]).abs().max())
    out["identity_patch_fired_once"] = all(iv.fired == 1 for iv in ivs)
    print(out, flush=True)
    assert out["hook_counts_ok"] and out["identity_patch_fired_once"] and out["same_argmax_instrumented_vs_reference"]
    return out


def o26prep():
    from looplens.data.codebook import make_world
    from looplens.models.ouro_adapter import OuroAdapter
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter(model_id=O26, revision=O26REV)
    cid = code_token_ids(ad.tok)
    info = {"T": ad.T, "L": ad.L, "d": ad.d, "hook_audit": hook_audit(ad, cid), "sets": {}}
    for d in DOMS:
        # o26test worlds must not duplicate any world used anywhere else
        sig = lambda w: (tuple(sorted(w["mapping"].items())), tuple(w["row_order"]))  # noqa: E731
        used = {sig(make_world(d, ns, k)) for ns, ks in (("calib", range(100)), ("edtrain", range(240)), ("test", range(300)),
                                                         ("confirm2", range(300)), ("confirm3", range(300))) for k in ks}
        info[f"o26test_{d}_duplicates_of_used_worlds"] = sum(sig(make_world(d, "o26test", k)) in used for k in range(150))
        for ns, ks in SETS.items():
            items, _ = build_world_items(ad.tok, d, "T2", ns, list(ks))
            n = len(items)
            cl, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=POST,
                                  capture_pos=np.array([[it["qpos"]] for it in items]), batch_size=512)
            np.savez(CACHE / f"o26_{ns}_{d}.npz", logits=cl, **{s: caps[s][:, 0] for s in POST})
            sc = score_codebook(items, np.arange(n), cl, cl)
            info["sets"][f"{ns}_{d}"] = {"n_items": n, "n_valid": int(sum(it["valid_pair"] for it in items)),
                                         "clean_acc": float(sc["retain_source"].mean()), "eligible": float(sc["eligible"].mean())}
            print(ns, d, info["sets"][f"{ns}_{d}"], flush=True)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=env(ad))
    (OUT / "o26_prep_info.json").write_text(json.dumps(info, indent=1, default=str))


def items_meta(d, ns):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(O26, revision=O26REV)
    items, _ = build_world_items(tok, d, "T2", ns, list(SETS[ns]))
    return items


def o26fit():
    from looplens.editors.rrr import fit_select
    rep = {}
    for d in DOMS:
        C = len(CLASSES[d])
        items = items_meta(d, "edtrain")
        z = np.load(CACHE / f"o26_edtrain_{d}.npz")
        wid = np.array([it["k"] for it in items])
        part = np.array([it["partner"] for it in items])
        valid = np.array([it["valid_pair"] for it in items])
        fi, vi = np.where((wid < 192) & valid)[0], np.where((wid >= 192) & valid)[0]
        eds = {}
        for s in POST[:3]:
            X = z[s].astype(np.float64)
            e, vmse = fit_select(X[fi], X[part[fi]], X[vi], X[part[vi]], [C - 1])
            e = e[C - 1]
            eds[s] = {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "rank": e.rank, "lam_rel": e.lam_rel}
            rep[f"{d}|{s}"] = {"val_mse": vmse[C - 1], "lam_rel": e.lam_rel, "n_fit_pairs": int(len(fi)),
                               "n_val_pairs": int(len(vi)), "delta_norm": float(norms(X[part[fi]] - X[fi]).mean())}
            print(d, s, rep[f"{d}|{s}"], flush=True)
        torch.save(eds, CACHE / f"o26_fit_{d}.pt")
    (OUT / "o26_fit_report.json").write_text(json.dumps(rep, indent=1))


def o26run():
    from looplens.models.ouro_adapter import OuroAdapter
    from v3_codebook import Ctx, Runner
    import v3_codebook
    v3_codebook.OUT = ROOT / "results/pilot_v3/runs"
    t0 = time.time()
    ad = OuroAdapter(model_id=O26, revision=O26REV)
    cid = code_token_ids(ad.tok)
    info = {}
    for d in DOMS:
        items, _ = build_world_items(ad.tok, d, "T2", "o26test", list(SETS["o26test"]))
        z = np.load(CACHE / f"o26_o26test_{d}.npz")
        cl = z["logits"]
        S = {s: z[s].astype(np.float64) for s in POST}
        sm = np.arange(0, len(items), max(1, len(items) // 64))
        lg, _ = run_arrays(ad, items, sm, [""] * len(sm), code_ids=cid)
        dev = float(np.abs(lg - cl[sm]).max())
        assert dev < 0.5 and (lg.argmax(1) == cl[sm].argmax(1)).all()
        eds = torch.load(CACHE / f"o26_fit_{d}.pt", weights_only=False)
        cx = Ctx(d, items, S, "o26test")
        name = f"o26_o26test_{d}"
        pd.DataFrame([{"item": i, "world": it["world_id"], "k": it["k"], "query": it["query"], "valid_pair": it["valid_pair"]}
                      for i, it in enumerate(items)]).to_parquet(v3_codebook.OUT / f"{name}_items.parquet")
        R = Runner(ad, items, cid, cl, name)
        for (i, j) in PAIRS:
            si, sj = f"it{i}_post", f"it{j}_post"
            Hi, Hip, Hj, Hjp = cx.H("post", i), cx.H("post", i, True), cx.H("post", j), cx.H("post", j, True)
            di, dj = Hip - Hi, Hjp - Hj
            ok = (norms(di) > EPS) & (norms(dj) > EPS)
            idx, di, dj, Hi, Hj = cx.valid[ok], di[ok], dj[ok], Hi[ok], Hj[ok]
            nj, c, u = norms(dj), cos(di, dj), unit(dj)
            dp = editor_delta(eds[si], Hi)
            meta = lambda cond: {"stage": 19, "cond": cond, "src": i, "tgt": j, "group": "post"}  # noqa: E731
            R.add(meta("C1_native"), idx, Hj, editor_delta(eds[sj], Hj), dj)
            R.add(meta("C2_direct"), idx, Hj, editor_delta(eds[si], Hj), dj)
            R.add(meta("C3_pred_transplant"), idx, Hj, dp, dj)
            R.add(meta("C4_src_oracle"), idx, Hj, di, dj)
            R.add(meta("C5_target_patch"), idx, Hj, dj, dj)
            R.add(meta("C7_nm_src_oracle"), idx, Hj, nj[:, None] * unit(di), dj, chk=check(nj[:, None] * unit(di), dj, nj, c))
            R.add(meta("S3_example_norm"), idx, Hj, (norms(Hj) / norms(Hi))[:, None] * dp, dj)
            rng = np.random.default_rng(seed_for("o26test", d, "post", i, j, "E"))
            for k in range(N_E):
                v, _ = orth_unit(iso_dirs(len(idx), dj.shape[1], rng), u)
                dd = matched(dj, c, v)
                R.add(meta("E_cos_random"), idx, Hj, dd, dj, k, chk=check(dd, dj, nj, c, v))
        R.save(name)
        info[d] = {"cache_max_logit_dev": dev, "n_runs": R.n_runs, "inference_sec": R.t_inf}
        print(d, info[d], flush=True)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=env(ad))
    (OUT / "o26_run_info.json").write_text(json.dumps(info, indent=1, default=str))


def qwen():
    from looplens.v2.dense import DenseAdapter
    from v2_stage12_dense import sites_of
    t0 = time.time()
    C12 = ROOT / "cache/pilot_v2/stage12"
    ad = DenseAdapter()
    cid = code_token_ids(ad.tok)
    G = sites_of(ad)
    f = torch.load(C12 / "fit.pt", weights_only=False)
    items, _ = build_world_items(ad.tok, "weekday", "T2", "test", range(300))
    meta = json.loads((C12 / "test_items.json").read_text())
    assert [(m["world_id"], m["query"]) for m in meta] == [(it["world_id"], it["query"]) for it in items]
    z = np.load(C12 / "test_clean.npz")
    cl = z["logits"]
    valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    part = np.array([items[i]["partner"] for i in valid])
    targets = [("end", 1), ("end", 2), ("mid", 1), ("mid", 2)]  # v2 Stage 12 validity rule (native & patch >= 80%)
    blocks = []
    for g, j in targets:
        sj = G[g][j - 1]
        Hj, Hjp = z[sj][valid].astype(np.float64), z[sj][part].astype(np.float64)
        dj = Hjp - Hj
        for i in (1, 2, 3):
            if i == j:
                continue
            si = G[g][i - 1]
            di = z[si][part].astype(np.float64) - z[si][valid].astype(np.float64)
            ok = (norms(di) > EPS) & (norms(dj) > EPS)
            nj, c, u = norms(dj[ok]), cos(di[ok], dj[ok]), unit(dj[ok])
            base = (g, i, j, sj, valid[ok], Hj[ok], dj[ok])
            blocks += [(*base, "C1_native", 0, editor_delta(f["editors"][sj], Hj[ok])), (*base, "C4_src_oracle", 0, di[ok]),
                       (*base, "C5_target_patch", 0, dj[ok]), (*base, "C7_nm_src_oracle", 0, nj[:, None] * unit(di[ok]))]
            rng = np.random.default_rng(seed_for("qwen-test", "weekday", g, i, j, "E"))
            for k in range(N_E):
                v, _ = orth_unit(iso_dirs(int(ok.sum()), dj.shape[1], rng), u)
                blocks.append((*base, "E_cos_random", k, matched(dj[ok], c, v)))
    idx = np.concatenate([b[4] for b in blocks])
    V = np.concatenate([b[5] + b[9] for b in blocks]).astype(np.float32)
    st = np.concatenate([[b[3]] * len(b[4]) for b in blocks])
    lg, _ = run_arrays(ad, items, idx, st, values=V, code_ids=cid, batch_size=512)
    sc = score_codebook(items, idx, lg, cl)
    rep = lambda k: np.concatenate([[b[k]] * len(b[4]) for b in blocks])  # noqa: E731
    df = pd.DataFrame({"item": idx, "world": [items[i]["world_id"] for i in idx], "group": rep(0), "src": rep(1),
                       "tgt": rep(2), "cond": rep(7), "k": rep(8), "success": sc["success"], "eligible": sc["eligible"],
                       "margin_change": sc["margin_change"],
                       "rel_norm": np.concatenate([norms(b[9]) / norms(b[6]) for b in blocks]),
                       "cos_u": np.concatenate([cos(b[9], b[6]) for b in blocks])})
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "qwen_runs_test_weekday.parquet", compression="zstd")
    print(df.groupby(["group", "src", "tgt", "cond"]).success.mean().unstack().round(3).to_string())
    info = {"n_runs": len(df), "sec": time.time() - t0, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "targets": targets, "sites": G, "model": ad.model_id, "revision": ad.revision}
    (OUT / "qwen_info.json").write_text(json.dumps(info, indent=1, default=str))


# ----------------------------------------------------------------------------- analysis (CPU)
O14_MAP = {  # Ouro-1.4B confirmation conditions matching the Stage 19 names (post-norm, same pairs)
    14: {"C_nm_src_oracle": "C7_nm_src_oracle", "E_cos_random": "E_cos_random", "B_src_oracle": "C4_src_oracle",
         "A_target": "C5_target_patch"},
    16: {"S0_unit": "C3_pred_transplant", "C2_direct": "C2_direct", "S3_example_norm": "S3_example_norm",
         "N0_native": "C1_native"}}
CONTR = [("C7_nm_src_oracle", "E_cos_random"), ("C3_pred_transplant", "C1_native"), ("S3_example_norm", "C1_native"),
         ("C2_direct", "C1_native"), ("C7_nm_src_oracle", "C4_src_oracle"), ("S3_example_norm", "C3_pred_transplant")]


def load_o14():
    from v3_analyze import load
    out = []
    for st, mp in O14_MAP.items():
        r = load("confirm", st, ["weekday", "month"])
        r = r[(r.group == "post") & r.cond.isin(mp)]
        nat = r[r.cond == "N0_native"]
        r = r[(r.cond != "N0_native") & r.apply(lambda x: (x.src, x.tgt) in PAIRS, axis=1)]
        for (i, j) in PAIRS:  # native at the pair's target loop
            out.append(nat[nat.tgt == j].assign(src=i))
        out.append(r)
    R = pd.concat(out, ignore_index=True)
    R["cond"] = R.cond.map({**O14_MAP[14], **O14_MAP[16]})
    R["model"] = "Ouro-1.4B (confirm3)"
    return R


def analyze():
    from looplens.evaluation.plotting import CONTROL, SLOTS, save, setup
    from looplens.v3.stats import boot_mean, paired
    from v3_analyze import load as _  # noqa: F401
    setup()
    import matplotlib.pyplot as plt
    rows, cis = [], []
    o26 = []
    for d in DOMS:
        r = pd.read_parquet(ROOT / f"results/pilot_v3/runs/o26_o26test_{d}_runs.parquet").merge(
            pd.read_parquet(ROOT / f"results/pilot_v3/runs/o26_o26test_{d}_blocks.parquet"), on="block").merge(
            pd.read_parquet(ROOT / f"results/pilot_v3/runs/o26_o26test_{d}_items.parquet")[["item", "world"]], on="item")
        o26.append(r.assign(domain=d, model="Ouro-2.6B (o26test)"))
    A = pd.concat([pd.concat(o26, ignore_index=True), load_o14()], ignore_index=True)
    A["pair"] = [f"L{i}→L{j}" for i, j in zip(A.src, A.tgt)]
    it = A.groupby(["model", "domain", "pair", "cond", "world", "item"]).success.mean().reset_index()
    W = it.groupby(["model", "domain", "pair", "cond", "world"]).success.mean().reset_index()
    for (m, d, p, c), x in W.groupby(["model", "domain", "pair", "cond"]):
        est, lo, hi, n = boot_mean(x)
        rows.append({"model": m, "domain": d, "pair": p, "cond": c, "success": est, "lo": lo, "hi": hi, "n_worlds": n})
    for m, g in W.groupby("model"):
        for scope in ["weekday+month, pooled pairs"] + [f"{d}, pooled pairs" for d in DOMS]:
            gg = g if scope.startswith("weekday+") else g[g.domain == scope.split(",")[0]]
            for a, b in CONTR:
                wa = gg[gg.cond == a].groupby(["domain", "world"]).success.mean().reset_index()
                wb = gg[gg.cond == b].groupby(["domain", "world"]).success.mean().reset_index()
                if len(wa) and len(wb):
                    cis.append({"model": m, "scope": scope, "a": a, "b": b, **paired(wa, wb)})
    # Qwen
    q = pd.read_parquet(OUT / "qwen_runs_test_weekday.parquet").assign(domain="weekday")
    q["pair"] = [f"{g}:Q{i}→Q{j}" for g, i, j in zip(q.group, q.src, q.tgt)]
    qi = q.groupby(["pair", "cond", "world", "item"]).success.mean().reset_index()
    qw = qi.groupby(["pair", "cond", "world"]).success.mean().reset_index().assign(domain="weekday")
    for (p, c), x in qw.groupby(["pair", "cond"]):
        est, lo, hi, n = boot_mean(x)
        rows.append({"model": "Qwen2.5-1.5B (v2 test, reference)", "domain": "weekday", "pair": p, "cond": c,
                     "success": est, "lo": lo, "hi": hi, "n_worlds": n})
    for scope in ["all valid pairs", "end", "mid"]:
        g = qw if scope == "all valid pairs" else qw[qw.pair.str.startswith(scope)]
        for a, b in (("C7_nm_src_oracle", "E_cos_random"), ("C5_target_patch", "E_cos_random"),
                     ("C5_target_patch", "C7_nm_src_oracle")):
            wa = g[g.cond == a].groupby(["domain", "world"]).success.mean().reset_index()
            wb = g[g.cond == b].groupby(["domain", "world"]).success.mean().reset_index()
            r = paired(wa, wb)
            c5 = g[g.cond == "C5_target_patch"].success.mean()
            cis.append({"model": "Qwen2.5-1.5B (v2 test, reference)", "scope": scope, "a": a, "b": b, **r,
                        "diff_over_C5": r["diff"] / c5})
    T, CI = pd.DataFrame(rows), pd.DataFrame(cis)
    o14 = CI[(CI.model.str.startswith("Ouro-1.4B")) & (CI.a == "C7_nm_src_oracle") & (CI.b == "E_cos_random")]
    c5_14 = T[T.model.str.startswith("Ouro-1.4B") & (T.cond == "C5_target_patch") & T.domain.isin(DOMS)].success.mean()
    c5_26 = T[T.model.str.startswith("Ouro-2.6B") & (T.cond == "C5_target_patch")].success.mean()
    CI.loc[CI.model.str.startswith("Ouro-1.4B"), "diff_over_C5"] = CI.loc[CI.model.str.startswith("Ouro-1.4B"), "diff"] / c5_14
    CI.loc[CI.model.str.startswith("Ouro-2.6B"), "diff_over_C5"] = CI.loc[CI.model.str.startswith("Ouro-2.6B"), "diff"] / c5_26
    T.to_csv(OUT / "cross_model_conditions.csv", index=False)
    CI.to_csv(OUT / "cross_model_paired_ci.csv", index=False)
    print(T[~T.model.str.startswith("Qwen")].pivot_table(index="cond", columns=["model", "domain", "pair"],
                                                        values="success").round(3).to_string())
    print(T[T.model.str.startswith("Qwen")].pivot_table(index="cond", columns="pair", values="success").round(3).to_string())
    print(CI[CI.scope.isin(["weekday+month, pooled pairs", "all valid pairs"])].round(4).to_string())
    # figure: C7 - E and transfer gaps, three models
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    cols = {"Ouro-1.4B (confirm3)": SLOTS[0], "Ouro-2.6B (o26test)": SLOTS[1], "Qwen2.5-1.5B (v2 test, reference)": CONTROL}
    ax = axes[0]
    for k, (m, col) in enumerate(cols.items()):
        sc = "all valid pairs" if m.startswith("Qwen") else "weekday+month, pooled pairs"
        x = CI[(CI.model == m) & (CI.scope == sc) & (CI.a == "C7_nm_src_oracle") & (CI.b == "E_cos_random")].iloc[0]
        ax.errorbar([100 * x["diff"]], [k], xerr=[[100 * (x["diff"] - x["lo"])], [100 * (x["hi"] - x["diff"])]], fmt="o",
                    color=col, ms=6, elinewidth=1.4)
        ax.text(100 * x["hi"] + 1.5, k, f"{100 * x['diff']:+.1f} pp  ({100 * x['diff_over_C5']:.0f}% of C5)", va="center",
                fontsize=7)
    ax.set_yticks(range(3), list(cols))
    ax.invert_yaxis()
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlim(-5, 75)
    ax.set_xlabel("C7 − E (pp): real source delta vs cosine/norm-matched random")
    ax.set_title("direction specificity beyond cosine and norm", loc="left")
    ax = axes[1]
    conds = ["C1_native", "C2_direct", "C3_pred_transplant", "S3_example_norm", "C4_src_oracle", "C7_nm_src_oracle",
             "E_cos_random", "C5_target_patch"]
    for k, m in enumerate(list(cols)[:2]):
        g = T[(T.model == m)].groupby("cond").success.mean()
        ax.plot([100 * g.get(c, np.nan) for c in conds], np.arange(len(conds)) + (k - 0.5) * 0.25, "o", color=cols[m],
                ms=5, label=m)
    ax.set_yticks(range(len(conds)), [c.replace("_", " ") for c in conds])
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.grid(axis="x", color="#ececec", lw=0.5)
    ax.set_xlabel("causal success (%), mean over weekday/month × 3 pairs")
    ax.set_title("Ouro-1.4B vs Ouro-2.6B (post-norm)", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    fig.suptitle("Stage 19 cross-model evidence (Ouro-2.6B exploratory, 150 worlds/domain; Qwen reference only)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, ROOT / "figures/v3/cross_model")
    import shutil
    for ext in (".pdf", ".png"):
        shutil.copy((ROOT / "figures/v3/cross_model").with_suffix(ext), (OUT / "cross_model").with_suffix(ext))


if __name__ == "__main__":
    {"o26prep": o26prep, "o26fit": o26fit, "o26run": o26run, "qwen": qwen, "analyze": analyze}[sys.argv[1]]()
