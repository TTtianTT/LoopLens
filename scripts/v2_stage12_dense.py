"""Pilot v2 Stage 12: dense-Transformer reference (Qwen2.5-1.5B, 28 layers) on the weekday T2 codebook task.

  v2_stage12_dense.py prep   (GPU) calibration clean accuracy (100 calib worlds) + edtrain states (240 worlds)
  v2_stage12_dense.py fit    (CPU) readers + ridge-RRR editors (rank 6) at the 8 sites
  v2_stage12_dense.py test   (GPU) 300 test worlds: C0 C1 C2 C3 C4 C5 C7 C8 for quarter pairs among q1-q3 at the
                             quarter-boundary and mid-quarter sites; clean states at all layers (dynamics)
Sites: 'end' group = output of layers 7/14/21/28 (q4 terminal); 'mid' group = output of layers 4/11/18/25
(floor((q - 0.5) * L / 4 + 0.5)); boundaries round(q * L / 4).
Reference only: not matched to Ouro in size, depth or training.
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
from looplens.v2.core import (apply_editor, build_world_items, code_token_ids, editor_delta, reader_predict,  # noqa: E402
                              rownorm, run_arrays, score_codebook)

D = "weekday"
OUT = ROOT / "results/pilot_v2/stage12"
CACHE = ROOT / "cache/pilot_v2/stage12"


def sites_of(ad_or_L):
    L = ad_or_L if isinstance(ad_or_L, int) else ad_or_L.L
    end = {q: round(q * L / 4) for q in (1, 2, 3, 4)}
    mid = {q: int(np.floor((q - 0.5) * L / 4 + 0.5)) for q in (1, 2, 3, 4)}
    return {"end": [f"it1_L{end[q]:02d}" for q in (1, 2, 3, 4)], "mid": [f"it1_L{mid[q]:02d}" for q in (1, 2, 3, 4)]}


def prep():
    from looplens.v2.dense import DenseAdapter
    t0 = time.time()
    ad = DenseAdapter()
    cid = code_token_ids(ad.tok)
    G = sites_of(ad)
    S8 = G["end"] + G["mid"]
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    info = {"model": ad.model_id, "revision": ad.revision, "L": ad.L, "d": ad.d, "sites": G}
    res = {}
    for T in ("T2",):
        items, _ = build_world_items(ad.tok, D, T, "calib", range(100))
        n = len(items)
        cl, _ = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, batch_size=256)
        sc = score_codebook(items, np.arange(n), cl, cl)
        res[T] = {"clean_acc": float(sc["retain_source"].mean()), "eligible": float(sc["eligible"].mean())}
        print(T, res[T], flush=True)
    info["calibration"] = res
    items, _ = build_world_items(ad.tok, D, "T2", "edtrain", range(240))
    n = len(items)
    cl, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=S8,
                          capture_pos=np.array([[it["qpos"]] for it in items]), batch_size=256)
    E = ad.core.embed_tokens.weight
    emb = E[torch.tensor([it["ids"][it["qpos"]] for it in items], device=E.device)].float().cpu().numpy()
    np.savez(CACHE / "edtrain.npz", emb=emb, **{s: caps[s][:, 0] for s in S8})
    (CACHE / "edtrain_items.json").write_text(json.dumps([{k: it[k] for k in ("world_id", "k", "query", "target", "partner",
                                                                               "valid_pair")} for it in items]))
    info["sec"] = time.time() - t0
    info["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (OUT / "prep_info.json").write_text(json.dumps(info, indent=1))


def fit():
    from looplens.editors.rrr import fit_select
    from looplens.probes.ridge import RidgeOVR
    torch.set_num_threads(16)
    info = json.loads((OUT / "prep_info.json").read_text())
    G = info["sites"]
    z = np.load(CACHE / "edtrain.npz")
    items = json.loads((CACHE / "edtrain_items.json").read_text())
    C = len(CLASSES[D])
    y = np.array([CLASSES[D].index(it["query"]) for it in items])
    wid = np.array([it["k"] for it in items])
    part = np.array([it["partner"] for it in items])
    fi, va = np.where(wid < 192)[0], np.where(wid >= 192)[0]
    out = {"readers": {}, "editors": {}, "report": {}}
    for s in ["emb"] + G["end"] + G["mid"]:
        X = z[s].astype(np.float64)
        m = RidgeOVR(X[fi], y[fi], C).select(X[va], y[va])
        out["readers"][s] = {"W": m.W.numpy(), "xm": m.xm.numpy(), "ym": m.ym.numpy(), "val_acc": m.val_acc}
        if s == "emb":
            continue
        eds, vmse = fit_select(X[fi], X[part[fi]], X[va], X[part[va]], [C - 1])
        e = eds[C - 1]
        out["editors"][s] = {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "lam_rel": e.lam_rel}
        out["report"][s] = {"reader_val_acc": m.val_acc, "editor_val_mse": vmse[C - 1],
                            "state_norm": float(rownorm(X[fi]).mean()), "delta_norm": float(rownorm(X[part[fi]] - X[fi]).mean())}
        print(s, out["report"][s], flush=True)
    torch.save(out, CACHE / "fit.pt")
    (OUT / "fit_report.json").write_text(json.dumps(out["report"], indent=1))


def test():
    from looplens.v2.dense import DenseAdapter
    t0 = time.time()
    ad = DenseAdapter()
    cid = code_token_ids(ad.tok)
    G = sites_of(ad)
    f = torch.load(CACHE / "fit.pt", weights_only=False)
    C = len(CLASSES[D])
    items, _ = build_world_items(ad.tok, D, "T2", "test", range(300))
    n = len(items)
    allL = [f"it1_L{l:02d}" for l in range(1, ad.L + 1)]
    cl, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=allL,
                          capture_pos=np.array([[it["qpos"]] for it in items]), batch_size=256)
    E = ad.core.embed_tokens.weight
    emb = E[torch.tensor([it["ids"][it["qpos"]] for it in items], device=E.device)].float().cpu().numpy()
    np.savez(CACHE / "test_clean.npz", logits=cl, emb=emb, **{s: caps[s][:, 0] for s in allL})
    (CACHE / "test_items.json").write_text(json.dumps([{k: it[k] for k in ("world_id", "k", "query", "target", "partner",
                                                                            "valid_pair")} for it in items]))
    valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    part = np.array([items[i]["partner"] for i in valid])
    S = {s: caps[s][:, 0].astype(np.float64) for s in allL}
    rng = np.random.default_rng(12)
    blocks = []
    for g, sites in G.items():
        for j in (1, 2, 3):
            sj = sites[j - 1]
            Hj, Hjp = S[sj][valid], S[sj][part]
            u = rng.normal(size=Hj.shape); u /= rownorm(u)[:, None]
            blocks += [(g, "C0_identity", j, j, Hj), (g, "C1_native", j, j, apply_editor(f["editors"][sj], Hj)),
                       (g, "C5_target_patch", j, j, Hjp), (g, "C8_random_nm", j, j, Hj + u * rownorm(Hjp - Hj)[:, None])]
            for i in (1, 2, 3):
                if i == j:
                    continue
                si_ = sites[i - 1]
                Ei = f["editors"][si_]
                Hi, Hip = S[si_][valid], S[si_][part]
                dso = Hip - Hi
                blocks += [(g, "C2_direct", i, j, apply_editor(Ei, Hj)), (g, "C3_pred_transplant", i, j, Hj + editor_delta(Ei, Hi)),
                           (g, "C4_oracle_src_delta", i, j, Hj + dso),
                           (g, "C7_nm_oracle_src", i, j, Hj + dso * (rownorm(Hjp - Hj) / rownorm(dso))[:, None])]
    idx = np.concatenate([valid] * len(blocks))
    V = np.concatenate([b[4] for b in blocks]).astype(np.float32)
    st = np.concatenate([[G[b[0]][b[3] - 1]] * len(valid) for b in blocks])
    lg, _ = run_arrays(ad, items, idx, st, values=V, code_ids=cid, batch_size=256)
    sc = score_codebook(items, idx, lg, cl)
    ytgt = np.array([CLASSES[D].index(items[i]["target"]) for i in valid])
    ldt = np.concatenate([reader_predict(f["readers"][G[b[0]][b[3] - 1]], b[4]) == ytgt for b in blocks])
    df = pd.DataFrame({"world": [items[i]["world_id"] for i in idx], "query": [items[i]["query"] for i in idx],
                       "group": np.concatenate([[b[0]] * len(valid) for b in blocks]),
                       "cond": np.concatenate([[b[1]] * len(valid) for b in blocks]),
                       "src_q": np.concatenate([[b[2]] * len(valid) for b in blocks]),
                       "tgt_q": np.concatenate([[b[3]] * len(valid) for b in blocks]),
                       "local_decode_target": ldt, **{k: v for k, v in sc.items() if k != "pred_code"}})
    df.to_parquet(OUT / "runs_test_weekday.parquet")
    print(df.groupby(["group", "cond", "src_q", "tgt_q"]).success.mean().round(3).to_string())
    info = {"n_items": n, "clean_acc": float(score_codebook(items, np.arange(n), cl, cl)["retain_source"].mean()),
            "sec": time.time() - t0, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "sites": G}
    (OUT / "test_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    {"prep": prep, "fit": fit, "test": test}[sys.argv[1]]()
