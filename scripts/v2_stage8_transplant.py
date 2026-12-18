"""Pilot v2 Stage 8 (GPU): delta transplantation on the causal codebook task (+ clean states for Stage 7).

Usage:
  v2_stage8_transplant.py val   DOMAIN             # alpha sweep for C12 on validation worlds edtrain 192-239
  v2_stage8_transplant.py run   DOMAIN NAMESPACE N # full condition set (reads configs/pilot_v2_stage8.json)
  v2_stage8_transplant.py clean DOMAIN NAMESPACE N # clean pass + states only (Stage 7, e.g. integer)

Edits replace the query-token state at site (loop j, group) of the T2 codebook prompt; editors are the
v1 in-format ridge-RRR editors (rank N-1, fitted on edtrain worlds 0-191). Conditions (see PILOT_V2_PLAN.md):
C0 identity, C1 native, C2 direct, C2ctr/C2std unlabeled-calibrated direct, C3 predicted transplant,
C4 oracle source delta, C5 target full patch, C6/C7 norm-matched, C8 random, C9 wrong-world delta,
C10 wrong-class delta, C11 class-mean delta, C12p/C12o validation scalar. Resumable per site group.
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
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402
from looplens.v2.core import (EDIT_SITES, GROUPS, apply_editor, build_world_items, code_token_ids,  # noqa: E402
                              editor_delta, reader_predict, rowcos, rownorm, run_arrays, score_codebook,
                              worlds_hash)

T = "T2"
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
LOOPS = (1, 2, 3)
OUT = ROOT / "results/pilot_v2/stage8"
CACHE = ROOT / "cache/pilot_v2"


def site(group, t):
    return GROUPS[group][t - 1]


def build_conditions(mode, d, items, S, fit, prep, cfg, group, rng):
    """Returns list of blocks (cond, src, tgt, item_idx [n], V [n,d], extra dict of per-run arrays)."""
    C = len(CLASSES[d])
    ref = C - 1
    cls = CLASSES[d]
    valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    part = np.array([items[i]["partner"] for i in valid])
    key = {(it["world_id"], it["query"]): i for i, it in enumerate(items)}
    ks = sorted({it["k"] for it in items})
    knext = {k: ks[(n + 1) % len(ks)] for n, k in enumerate(ks)}
    wname = {it["k"]: it["world_id"] for it in items}
    ww = np.array([key[(wname[knext[items[i]["k"]]], items[i]["query"])] for i in valid])  # other world, same class
    wwp = np.array([items[j]["partner"] for j in ww])
    # wrong class c'' != c, succ(c): deterministic per item
    alt = []
    for i in valid:
        c = items[i]["query"]
        choices = [x for x in cls if x not in (c, items[i]["target"])]
        alt.append(key[(items[i]["world_id"], choices[rng.integers(len(choices))])])
    alt = np.array(alt)
    alt_code = np.array([items[j]["code"] for j in alt])
    qcls = np.array([cls.index(items[i]["query"]) for i in valid])
    blocks = []
    for j in LOOPS:
        sj = site(group, j)
        Hj, Hjp = S[sj][valid], S[sj][part]
        dj_orc = Hjp - Hj
        dj_nat = editor_delta(fit["editors"][sj][ref], Hj)
        ctx = {"Hj": Hj, "Hjp": Hjp, "dj_nat": dj_nat, "dj_orc": dj_orc}
        if mode == "run":
            u = rng.normal(size=Hj.shape); u /= rownorm(u)[:, None]
            blocks += [("C0_identity", j, j, Hj, {}), ("C1_native", j, j, Hj + dj_nat, {}),
                       ("C5_target_patch", j, j, Hjp, {}),
                       ("C8_random_nm", j, j, Hj + u * rownorm(dj_orc)[:, None], {})]
        for i in LOOPS:
            si_ = site(group, i)
            Ei = fit["editors"][si_][ref]
            Hi, Hip = S[si_][valid], S[si_][part]
            di_pred = editor_delta(Ei, Hi)
            di_orc = Hip - Hi
            if mode == "val":
                for kind, dd in (("C12p_scalar_pred", di_pred), ("C12o_scalar_orc", di_orc)):
                    for a in ALPHAS:
                        blocks.append((kind, i, j, Hj + a * dd, {"alpha": np.full(len(valid), a)}))
                continue
            if i != j:
                st_i, st_j = prep["stats"][si_], prep["stats"][sj]
                z = Hj - st_j["mu"] + st_i["mu"]
                d_ctr = editor_delta(Ei, z)
                zs = (Hj - st_j["mu"]) / st_j["sd"] * st_i["sd"] + st_i["mu"]
                d_std = editor_delta(Ei, zs) * (st_j["sd"] / st_i["sd"])
                blocks += [("C2_direct", i, j, apply_editor(Ei, Hj), {}),
                           ("C2ctr_direct_tgtcenter", i, j, Hj + d_ctr, {}),
                           ("C2std_direct_tgtstd", i, j, Hj + d_std, {}),
                           ("C3_pred_transplant", i, j, Hj + di_pred, {}),
                           ("C4_oracle_src_delta", i, j, Hj + di_orc, {}),
                           ("C6_nm_pred_transplant", i, j, Hj + di_pred * (rownorm(dj_nat) / rownorm(di_pred))[:, None], {}),
                           ("C7_nm_oracle_src", i, j, Hj + di_orc * (rownorm(dj_orc) / rownorm(di_orc))[:, None], {})]
            blocks += [("C9_wrong_world", i, j, Hj + (S[si_][wwp] - S[si_][ww]), {}),
                       ("C10_wrong_class", i, j, Hj + (S[si_][alt] - Hi), {"alt_code": alt_code}),
                       ("C11_class_mean", i, j, Hj + prep["class_mean_delta"][si_][qcls], {})]
            for kind, dd in (("C12p_scalar_pred", di_pred), ("C12o_scalar_orc", di_orc)):
                a = cfg["alpha"][f"{d}|{group}|{i}|{j}|{kind}"]
                blocks.append((kind, i, j, Hj + a * dd, {"alpha": np.full(len(valid), a)}))
        for b in blocks:
            if b[2] == j and "ctx" not in b[4]:
                b[4]["ctx"] = ctx
    return valid, blocks


def main():
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    if mode == "val":
        ns, ks = "edtrain", list(range(192, 240))
    else:
        ns, n = sys.argv[3], int(sys.argv[4])
        ks = list(range(n))
    cfg = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text()) if mode == "run" else None
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    items, worlds = build_world_items(ad.tok, d, T, ns, ks)
    n_items = len(items)
    tag = f"{ns}_{d}"
    # ---- clean pass (+ states at the 8 edit sites, query token)
    cpath = CACHE / f"clean_{tag}.npz"
    if cpath.exists():
        z = np.load(cpath)
        clean_logits = z["logits"]
        S = {s: z[s].astype(np.float64) for s in EDIT_SITES}
    else:
        clean_logits, caps = run_arrays(ad, items, np.arange(n_items), [""] * n_items, code_ids=cid,
                                        capture_sites=EDIT_SITES, capture_pos=np.array([[it["qpos"]] for it in items]))
        np.savez(cpath, logits=clean_logits, **{s: caps[s][:, 0] for s in EDIT_SITES})
        S = {s: caps[s][:, 0].astype(np.float64) for s in EDIT_SITES}
    meta = [{k: it[k] for k in ("world_id", "k", "query", "target", "code", "target_code", "qpos", "partner",
                                "valid_pair", "table")} for it in items]
    (CACHE / f"clean_{tag}_items.json").write_text(json.dumps({"template": T, "namespace": ns, "worlds_hash":
                                                               worlds_hash(worlds), "items": meta}))
    clean = score_codebook(items, np.arange(n_items), clean_logits, clean_logits)
    info = {"mode": mode, "domain": d, "namespace": ns, "n_worlds": len(ks), "n_items": n_items,
            "n_valid_pairs": int(sum(it["valid_pair"] for it in items)), "clean_acc": float(clean["retain_source"].mean()),
            "eligible": float(clean["eligible"].mean()), "worlds_hash": worlds_hash(worlds)}
    print(info, f"{time.time() - t0:.0f}s", flush=True)
    if mode == "clean":
        info["sec"] = time.time() - t0
        (OUT / f"info_{mode}_{tag}.json").write_text(json.dumps(info, indent=1))
        return
    fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    prep = torch.load(CACHE / f"prep_{d}.pt", weights_only=False)
    C = len(CLASSES[d])
    n_runs = 0
    for group in ("post", "L12"):
        part_path = OUT / f"runs_{mode}_{tag}_{group}.parquet"
        if part_path.exists():
            print("skip", part_path.name, flush=True)
            continue
        rng = np.random.default_rng(20261218 + (0 if group == "post" else 1))
        valid, blocks = build_conditions(mode, d, items, S, fit, prep, cfg, group, rng)
        idx = np.concatenate([valid] * len(blocks))
        V = np.concatenate([b[3] for b in blocks]).astype(np.float32)
        sites = np.concatenate([[site(group, b[2])] * len(valid) for b in blocks])
        print(group, "runs", len(idx), f"{time.time() - t0:.0f}s", flush=True)
        lg, _ = run_arrays(ad, items, idx, sites, values=V, code_ids=cid, batch_size=512)
        sc = score_codebook(items, idx, lg, clean_logits)
        rec = {"world": [items[i]["world_id"] for i in idx], "query": [items[i]["query"] for i in idx],
               "cond": np.concatenate([[b[0]] * len(valid) for b in blocks]),
               "src_loop": np.concatenate([[b[1]] * len(valid) for b in blocks]),
               "tgt_loop": np.concatenate([[b[2]] * len(valid) for b in blocks])}
        rec.update({k: v for k, v in sc.items()})
        # geometry of the injected delta relative to native predicted / target oracle deltas
        dn, cn, co, rl, ldt, lds, al, ac = [], [], [], [], [], [], [], []
        for b in blocks:
            ctx = b[4]["ctx"]
            delta = b[3] - ctx["Hj"]
            dn.append(rownorm(delta)); cn.append(rowcos(delta, ctx["dj_nat"])); co.append(rowcos(delta, ctx["dj_orc"]))
            rl.append(rownorm(b[3] - ctx["Hjp"]) / (rownorm(ctx["dj_orc"]) + 1e-12))
            p = reader_predict(fit["readers"][(site(group, b[2]), "qpos")], b[3])
            ldt.append(p == np.array([CLASSES[d].index(items[i]["target"]) for i in valid]))
            lds.append(p == np.array([CLASSES[d].index(items[i]["query"]) for i in valid]))
            al.append(b[4].get("alpha", np.full(len(valid), np.nan)))
            ac.append(b[4].get("alt_code", np.full(len(valid), "")))
        rec.update(delta_norm=np.concatenate(dn), cos_native=np.concatenate(cn), cos_oracle=np.concatenate(co),
                   rel_l2_to_target=np.concatenate(rl), local_decode_target=np.concatenate(ldt),
                   local_decode_source=np.concatenate(lds), alpha=np.concatenate(al), alt_code=np.concatenate(ac))
        df = pd.DataFrame(rec)
        df["alt_hit"] = df.pred_code == df.alt_code
        df["group"] = group
        df["domain"] = d
        for c in ("world", "query", "cond", "pred_code", "alt_code", "group", "domain"):
            df[c] = df[c].astype("category")
        df.to_parquet(part_path)
        n_runs += len(df)
        g = df.groupby(["cond", "src_loop", "tgt_loop"], observed=True).success.mean().unstack("tgt_loop")
        print(g.round(3).to_string(), flush=True)
    info.update(n_runs_this_job=n_runs, sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                env=environment_record(ad))
    (OUT / f"info_{mode}_{tag}.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", info["sec"], flush=True)


if __name__ == "__main__":
    main()
