"""Pilot v2 Stage 13: low-cost shared editors (post-norm, loops 1-3, codebook T2), no backbone training.

  v2_stage13_shared.py fit DOMAIN    (CPU) fit all editors on edtrain worlds (v1 cache)
  v2_stage13_shared.py test DOMAIN   (GPU) causal success on the 300 v1 test worlds (clean states from Stage 8)

Matched budget: every method sees the same 192 fit worlds (0-191) exactly once, i.e. the same number of labelled
pairs (192 x C), split by world into equal per-loop shares (worlds k % 3 -> loop 1/2/3 for 3-loop methods,
k % 2 -> loop 2/3 for 2-loop methods). lambda per editor on validation worlds 192-239 (pairs from the loops the
editor is trained on). Rank r = N-1 unless stated.
  M1 loop-specific (matched: each loop's editor uses only its 64-world share)   3 editors x rank r
  M1full loop-specific on all 192 worlds per loop (v1 editors; 3x the labels)   reference, NOT matched
  M2 shared over loops 1-3                                                      1 x rank r
  M3 shared over loops 2-3 (applied to loop 1 out of distribution)              1 x rank r
  M4 loop-1 editor (64 worlds) + shared 2-3 editor (128 worlds)                 2 x rank r
  M5 shared 1-3 with per-loop centring and scale (unlabeled mean, RMS)          1 x rank r + 3(d+1) stats
  M6 matched-capacity shared 1-3 with rank 2r (= parameters of M4)              1 x rank 2r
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
from looplens.data.load import SITES  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v2.core import editor_delta  # noqa: E402

OUT = ROOT / "results/pilot_v2/stage13"
CACHE = ROOT / "cache/pilot_v2/stage13"
POST = {1: "it1_post", 2: "it2_post", 3: "it3_post"}


def ed_dict(e):
    return {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "rank": e.rank, "lam_rel": e.lam_rel}


def n_params(ed, d):
    return int(ed["left"].size + ed["right"].size + 2 * d)


def fit(d):
    from looplens.editors.rrr import fit_select
    torch.set_num_threads(16)
    C = len(CLASSES[d])
    r = C - 1
    meta = json.loads((ROOT / f"cache/stage4/edtrain_{d}_items.json").read_text())["items"]
    S = np.load(ROOT / f"cache/stage4/edtrain_{d}_states.npy", mmap_mode="r")
    wid = np.array([int(m["world_id"].split("-")[-1]) for m in meta])
    key = {(m["world_id"], m["query"]): i for i, m in enumerate(meta)}
    part = np.array([key[(m["world_id"], m["target"])] for m in meta])
    X = {t: np.asarray(S[SITES.index(s), :, 0], np.float64) for t, s in POST.items()}
    fit_w, val_w = wid < 192, wid >= 192
    stats = {t: {"mu": X[t][fit_w].mean(0), "rms": float(np.sqrt(((X[t][fit_w] - X[t][fit_w].mean(0)) ** 2).sum(1).mean()))}
             for t in POST}

    def pairs(loops_worlds, norm=False):
        A, B = [], []
        for t, wmask in loops_worlds:
            ii = np.where(wmask)[0]
            xa, xb = X[t][ii], X[t][part[ii]]
            if norm:
                xa = (xa - stats[t]["mu"]) / stats[t]["rms"]
                xb = (xb - stats[t]["mu"]) / stats[t]["rms"]
            A.append(xa); B.append(xb)
        return np.concatenate(A), np.concatenate(B)

    def train(loops_worlds, val_loops, rank, norm=False):
        t0 = time.time()
        Xa, Xb = pairs(loops_worlds, norm)
        Va, Vb = pairs([(t, val_w) for t in val_loops], norm)
        eds, vmse = fit_select(Xa, Xb, Va, Vb, [rank])
        return ed_dict(eds[rank]), {"n_pairs": int(len(Xa)), "val_mse": vmse[rank], "fit_sec": time.time() - t0}

    k3 = {t: fit_w & (wid % 3 == t - 1) for t in POST}
    k2 = {2: fit_w & (wid % 2 == 0), 3: fit_w & (wid % 2 == 1)}
    out, rep = {}, {}
    for t in POST:
        out[f"M1_t{t}"], rep[f"M1_t{t}"] = train([(t, k3[t])], [t], r)
    out["M2"], rep["M2"] = train([(t, k3[t]) for t in POST], [1, 2, 3], r)
    out["M3"], rep["M3"] = train([(2, k2[2]), (3, k2[3])], [2, 3], r)
    k23 = {2: fit_w & (wid % 3 == 1), 3: fit_w & (wid % 3 == 2)}
    out["M4_t1"], rep["M4_t1"] = train([(1, k3[1])], [1], r)
    out["M4_t23"], rep["M4_t23"] = train([(2, k23[2]), (3, k23[3])], [2, 3], r)
    out["M5"], rep["M5"] = train([(t, k3[t]) for t in POST], [1, 2, 3], r, norm=True)
    out["M6"], rep["M6"] = train([(t, k3[t]) for t in POST], [1, 2, 3], 2 * r)
    out["stats"] = stats
    dim = X[1].shape[1]
    params = {"M1": 3 * n_params(out["M1_t1"], dim), "M1full": 3 * n_params(out["M1_t1"], dim), "M2": n_params(out["M2"], dim),
              "M3": n_params(out["M3"], dim), "M4": n_params(out["M4_t1"], dim) + n_params(out["M4_t23"], dim),
              "M5": n_params(out["M5"], dim) + 3 * (dim + 1), "M6": n_params(out["M6"], dim)}
    labels = {"M1": 192 * C, "M1full": 3 * 192 * C, "M2": 192 * C, "M3": 192 * C, "M4": 192 * C, "M5": 192 * C, "M6": 192 * C}
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(out, CACHE / f"editors_{d}.pt")
    (OUT / f"fit_report_{d}.json").write_text(json.dumps({"fit": rep, "params": params, "labelled_pairs": labels,
                                                         "rank": r}, indent=1))
    print(d, json.dumps(rep), params, flush=True)


def apply(out, method, t, H, fit_v1, C):
    if method == "M1full":
        return H + editor_delta(fit_v1["editors"][POST[t]][C - 1], H)
    if method == "M1":
        return H + editor_delta(out[f"M1_t{t}"], H)
    if method in ("M2", "M3", "M6"):
        return H + editor_delta(out[method], H)
    if method == "M4":
        return H + editor_delta(out["M4_t1"] if t == 1 else out["M4_t23"], H)
    if method == "M5":
        st = out["stats"][t]
        z = (H - st["mu"]) / st["rms"]
        return H + editor_delta(out["M5"], z) * st["rms"]
    raise ValueError(method)


def test(d):
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    from looplens.v2.core import build_world_items, code_token_ids, run_arrays, score_codebook
    t0 = time.time()
    C = len(CLASSES[d])
    out = torch.load(CACHE / f"editors_{d}.pt", weights_only=False)
    fit_v1 = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    items, _ = build_world_items(ad.tok, d, "T2", "test", range(300))
    z = np.load(ROOT / f"cache/pilot_v2/clean_test_{d}.npz")
    valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    methods = ["M1", "M1full", "M2", "M3", "M4", "M5", "M6"]
    blocks = []
    for t in POST:
        H = z[POST[t]][valid].astype(np.float64)
        for m in methods:
            blocks.append((m, t, apply(out, m, t, H, fit_v1, C)))
    idx = np.concatenate([valid] * len(blocks))
    V = np.concatenate([b[2] for b in blocks]).astype(np.float32)
    st = np.concatenate([[POST[b[1]]] * len(valid) for b in blocks])
    tm = time.time()
    lg, _ = run_arrays(ad, items, idx, st, values=V, code_ids=cid)
    t_inf = time.time() - tm
    sc = score_codebook(items, idx, lg, z["logits"])
    df = pd.DataFrame({"world": [items[i]["world_id"] for i in idx], "query": [items[i]["query"] for i in idx],
                       "method": np.concatenate([[b[0]] * len(valid) for b in blocks]),
                       "loop": np.concatenate([[b[1]] * len(valid) for b in blocks]),
                       **{k: v for k, v in sc.items() if k != "pred_code"}})
    df["domain"] = d
    df.to_parquet(OUT / f"runs_test_{d}.parquet")
    print(df.groupby(["method", "loop"]).success.mean().unstack().round(3).to_string())
    info = {"domain": d, "n_runs": len(df), "sec": time.time() - t0, "inference_sec": t_inf,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "env": environment_record(ad)}
    (OUT / f"test_info_{d}.json").write_text(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]](sys.argv[2])
