"""Stage 6d (GPU): alignment-assisted editing in the causal codebook test (condition 8).

At target site j (loops 1-3 post-norm, loops 1-4 layer 12) with the in-format editor E_i of another
site i (same group, rank N-1):
    z = A_{j->i}(h_j);  delta = E_i(z) - z;  h_new = h_j + B_lin_{i->j}(delta)
A: WikiText alignment maps (no task labels). Primary method (pre-specified): A4 orthogonal Procrustes.
Secondary: A1 centering, A2 scalar, A5 ridge, A6 low-rank (rank chosen by alignment-validation MSE).
Controls: shuffled-pair A4/A5 maps; direct edit rescaled to the norm of the A4 / A5 aligned delta.
Same 300 test worlds as Stage 4 (deterministic world ids) -> paired comparisons.
Usage: stage6_causal.py DOMAIN [N_WORLDS]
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
from looplens.alignment.align import AffineMap  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.interventions.codebook_eval import EDIT_SITES, GROUP, apply_editor, build_items, clean_pass, score_runs  # noqa: E402
from looplens.interventions.runner import run_items  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402

OUT = ROOT / "results/pilot_v1/stage6"
TARGET_SITES = ["it1_post", "it2_post", "it3_post", "it1_L12", "it2_L12", "it3_L12", "it4_L12"]


def load_maps():
    raw = torch.load(ROOT / "cache/stage6/alignment_maps.pt", weights_only=False)
    return {k: {m: (AffineMap(**a), AffineMap(**b)) for m, (a, b) in v.items()} for k, v in raw.items()}


def best_lowrank(group_maps_csv, j, i):
    df = pd.read_csv(group_maps_csv)
    s = df[(df.src_site == j) & (df.tgt_site == i) & df.method.str.match(r"^A6_r\d+$")]
    return s.sort_values("val_rel_mse").method.iloc[0]


def main():
    d = sys.argv[1]
    n_worlds = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    t0 = time.time()
    T = json.loads((ROOT / "results/pilot_v1/stage4/calibration_decision.json").read_text())["chosen_template"]
    fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    maps = load_maps()
    C = len(CLASSES[d]); ref = C - 1
    ad = OuroAdapter()
    items = build_items(ad.tok, d, T, "test", n_worlds)
    cid, clean_logits, caps, _, _ = clean_pass(ad, items)
    valid = [i for i, it in enumerate(items) if it["valid_pair"]]
    vi = np.array(valid)
    runs = []
    for j in TARGET_SITES:
        H = caps[j][vi].astype(np.float64)
        Hp = caps[j][np.array([items[i]["partner"] for i in valid])].astype(np.float64)
        for i in EDIT_SITES:
            if i == j or GROUP[i] != GROUP[j]:
                continue
            E = fit["editors"][i][ref]
            mp = maps[(j, i)]
            lr = best_lowrank(OUT / "alignment_maps.csv", j, i)
            direct = apply_editor(E, H)
            conds = {}
            for name in ["A1", "A2", "A4", "A5", lr, "shuf_A4", "shuf_A5"]:
                A, B = mp[name]
                z = A(H)
                conds["aligned_" + ("A6best" if name == lr else name)] = H + B.lin(apply_editor(E, z) - z)
            for name in ["A4", "A5"]:
                dn = np.linalg.norm(conds["aligned_" + name] - H, axis=1)
                dd = np.linalg.norm(direct - H, axis=1)
                conds[f"normmatched_direct_{name}"] = H + (direct - H) * (dn / np.maximum(dd, 1e-12))[:, None]
            for cname, V in conds.items():
                for k, it in enumerate(valid):
                    runs.append({"item": it, "site": j, "value": V[k].astype(np.float32), "condition": cname,
                                 "src_site": i, "lowrank_choice": lr if cname == "aligned_A6best" else None,
                                 "delta_norm": float(np.linalg.norm(V[k] - H[k])),
                                 "delta_cos": float(np.dot(V[k] - H[k], Hp[k] - H[k]) /
                                                    (np.linalg.norm(V[k] - H[k]) * np.linalg.norm(Hp[k] - H[k]) + 1e-12))})
    print(d, "runs", len(runs), f"{time.time() - t0:.0f}s", flush=True)
    cl, _, _ = run_items(ad, items, runs, cid)
    df = score_runs(items, runs, cl, clean_logits, ["condition", "site", "src_site", "lowrank_choice", "delta_norm", "delta_cos"])
    # local decodability with the in-format reader at the edit site
    tgt = np.array([CLASSES[d].index(items[r["item"]]["target"]) for r in runs])
    loc = np.full(len(runs), -1)
    for s in TARGET_SITES:
        idx = [k for k, r in enumerate(runs) if r["site"] == s]
        rd = fit["readers"][(s, "qpos")]
        V = np.stack([runs[k]["value"] for k in idx]).astype(np.float64)
        loc[idx] = ((V - rd["xm"]) @ rd["W"] + rd["ym"]).argmax(1)
    df["local_decode_target"] = loc == tgt
    df["domain"] = d
    df.to_parquet(OUT / f"causal_aligned_{d}.parquet")
    info = {"domain": d, "n_runs": len(runs), "sec": time.time() - t0, "env": environment_record(ad),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    (OUT / f"causal_aligned_info_{d}.json").write_text(json.dumps(info, indent=1))
    print(df.pivot_table(index="condition", columns="site", values="success").round(3))


if __name__ == "__main__":
    main()
