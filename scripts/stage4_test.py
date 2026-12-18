"""Stage 4d (GPU): causal codebook test on >=300 fresh TEST worlds per domain.

Conditions at each edit site s (query token, single position):
  identity (own clean state), full_patch (counterfactual state), native (E_s rank N-1), native_r32,
  mean_delta (rank 0), shuffled (shuffled-target editor), stage1_native (generic-sentence editor),
  random (norm matched to the native delta), direct_<i> (E_i rank N-1 trained at another site i of
  the same group).
Clean original / clean counterfactual accuracies come from the clean pass.
Sanity: query-suffix multi-position patch (all positions from the query to the end) at it1/it2 post-norm.
Survival: for the first 100 worlds, reader scores at all 20 sites (query + final token) after edits.
Usage: stage4_test.py DOMAIN [N_WORLDS]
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
from looplens.interventions.codebook_eval import (ALL20, EDIT_SITES, GROUP, apply_editor, build_items,  # noqa: E402
                                                  clean_pass, readers_to_torch, score_runs)
from looplens.interventions.runner import run_items  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402

OUT = ROOT / "results/pilot_v1/stage4"
SURV_WORLDS = 100
SURV_CONDS = {"identity", "full_patch", "native", "random"} | {f"direct_{s}" for s in EDIT_SITES}


def build_runs(items, caps, fit, C, seed=0):
    ref = C - 1
    valid = [i for i, it in enumerate(items) if it["valid_pair"]]
    vi = np.array(valid)
    rng = np.random.default_rng(seed)
    runs = []
    for s in EDIT_SITES:
        H = caps[s][vi].astype(np.float64)
        Hp = caps[s][np.array([items[i]["partner"] for i in valid])].astype(np.float64)
        E = fit["editors"][s]
        nat = apply_editor(E[ref], H)
        u = rng.normal(size=H.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
        conds = {"identity": H, "full_patch": Hp, "native": nat, "native_r32": apply_editor(E[32], H),
                 "mean_delta": apply_editor(E[0], H), "shuffled": apply_editor(fit["shuffled"][s], H),
                 "stage1_native": apply_editor(fit["stage1"][s], H),
                 "random": H + np.linalg.norm(nat - H, axis=1, keepdims=True) * u}
        for s2 in EDIT_SITES:
            if s2 != s and GROUP[s2] == GROUP[s]:
                conds[f"direct_{s2}"] = apply_editor(fit["editors"][s2][ref], H)
        for cname, V in conds.items():
            src = s if not cname.startswith("direct_") else cname[len("direct_"):]
            for k, i in enumerate(valid):
                runs.append({"item": i, "site": s, "value": V[k].astype(np.float32), "condition": cname,
                             "src_site": src, "delta_norm": float(np.linalg.norm(V[k] - H[k])),
                             "true_delta_norm": float(np.linalg.norm(Hp[k] - H[k])),
                             "delta_cos": float(np.dot(V[k] - H[k], Hp[k] - H[k]) /
                                                (np.linalg.norm(V[k] - H[k]) * np.linalg.norm(Hp[k] - H[k]) + 1e-12))})
    return runs


def local_decodability(items, runs, fit, C):
    """Non-causal: in-format reader (query token, edit site) applied to the edited vector.
    Returns predicted class index per run."""
    pred = np.full(len(runs), -1)
    for s in EDIT_SITES:
        idx = [k for k, r in enumerate(runs) if r.get("site") == s and "value" in r]
        if not idx:
            continue
        rd = fit["readers"][(s, "qpos")]
        V = np.stack([runs[k]["value"] for k in idx]).astype(np.float64)
        pred[idx] = ((V - rd["xm"]) @ rd["W"] + rd["ym"]).argmax(1)
    return pred


def main():
    d = sys.argv[1]
    n_worlds = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    t0 = time.time()
    T = json.loads((OUT / "calibration_decision.json").read_text())["chosen_template"]
    fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    C = len(CLASSES[d])
    ad = OuroAdapter()
    items = build_items(ad.tok, d, T, "test", n_worlds)
    cid, clean_logits, caps, scaps, qkeys = clean_pass(ad, items)
    runs = build_runs(items, caps, fit, C)
    print(d, "items", len(items), "runs", len(runs), f"{time.time() - t0:.0f}s", flush=True)
    # clean records (condition clean_original); clean counterfactual = partner's clean record
    clean_runs = [{"item": i, "site": None, "condition": "clean_original"} for i in range(len(items))]
    cf_runs = [{"item": i, "site": None, "condition": "clean_counterfactual"} for i in range(len(items))]
    cl, _, _ = run_items(ad, items, runs, cid)
    df = score_runs(items, runs, cl, clean_logits, ["condition", "site", "src_site", "delta_norm", "true_delta_norm", "delta_cos"])
    lp = local_decodability(items, runs, fit, C)
    tgt_idx = np.array([CLASSES[d].index(items[r["item"]]["target"]) for r in runs])
    src_idx = np.array([CLASSES[d].index(items[r["item"]]["query"]) for r in runs])
    df["local_decode_target"] = lp == tgt_idx
    df["local_decode_source"] = lp == src_idx
    dc = score_runs(items, clean_runs, clean_logits, clean_logits, ["condition"])
    # counterfactual prompt: success = partner prompt predicts the target code
    cfl = clean_logits[np.array([it["partner"] for it in items])]
    dcf = score_runs(items, cf_runs, cfl, clean_logits, ["condition"])
    # multi-position query-suffix sanity patch (first 50 worlds)
    ms_runs = []
    for i, it in enumerate(items):
        if it["valid_pair"] and int(it["world_id"].split("-")[-1]) < 50:
            for s in ("it1_post", "it2_post"):
                ms_runs.append({"item": i, "site": s, "condition": "suffix_multipos_patch",
                                "positions": [it[k] for k in qkeys], "values": list(scaps[s][it["partner"]])})
    ml, _, _ = run_items(ad, items, ms_runs, cid)
    dm = score_runs(items, ms_runs, ml, clean_logits, ["condition", "site"])
    part = np.array([items[r["item"]]["partner"] for r in ms_runs])
    dm["max_abs_logit_diff_vs_counterfactual"] = np.abs(ml - clean_logits[part]).max(1)
    allr = pd.concat([dc, dcf, df, dm], ignore_index=True)
    allr["domain"] = d
    allr.to_parquet(OUT / f"runs_{d}.parquet")
    # survival tracking with readers at all 20 sites
    surv = [r for r in runs if r["condition"] in SURV_CONDS and GROUP[r["site"]] == "post" and r["site"] != "it4_post"
            and int(items[r["item"]]["world_id"].split("-")[-1]) < SURV_WORLDS]
    surv += [{"item": i, "site": None, "condition": "clean_original", "src_site": None} for i in range(len(items))
             if int(items[i]["world_id"].split("-")[-1]) < SURV_WORLDS]
    readers = readers_to_torch(fit)
    _, _, scores = run_items(ad, items, surv, cid, capture_pos_keys=("qpos", "last"), readers=readers,
                             reader_sites=ALL20)
    meta = pd.DataFrame([{"item": r["item"], "condition": r["condition"], "site": r.get("site"), "src_site": r.get("src_site"),
                          "query_idx": CLASSES[d].index(items[r["item"]]["query"]),
                          "target_idx": CLASSES[d].index(items[r["item"]]["target"]),
                          "world": items[r["item"]]["world_id"]} for r in surv])
    meta.to_parquet(OUT / f"survival_meta_{d}.parquet")
    np.savez_compressed(ROOT / f"cache/stage4/survival_scores_{d}.npz",
                        **{f"{s}|{k}": v for (s, k), v in scores.items()})
    info = {"domain": d, "template": T, "n_worlds": n_worlds, "n_items": len(items), "n_runs": len(runs),
            "n_valid_pairs": int(sum(it["valid_pair"] for it in items)), "sec": time.time() - t0,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "env": environment_record(ad)}
    (OUT / f"test_info_{d}.json").write_text(json.dumps(info, indent=1))
    g = df[df.condition.isin(["native", "full_patch", "random", "identity"])].groupby(["condition", "site"]).success.mean().unstack()
    print(g.round(3))
    print("suffix multipos", dm.groupby("site").success.mean().to_dict(), dm.max_abs_logit_diff_vs_counterfactual.max())
    print(info["sec"])


if __name__ == "__main__":
    main()
