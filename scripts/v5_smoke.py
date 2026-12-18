"""Pilot v5 smoke: validate the suffix-replay engine against the full forward and measure throughput.

  v5_smoke.py ouro    # Ouro-1.4B: clean logits/states, edited logits, VJPs vs v4 grads(), throughput (confirm4 worlds 0-7)
  v5_smoke.py qwen|qwen32   # Qwen2.5-1.5B (BF16 | FP32): clean + edited logits vs dense_forward (layer sites)
  v5_smoke.py o26     # Ouro-2.6B: clean + edited logits vs full forward
Writes results/pilot_v5/smoke/smoke_{model}.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.v2.core import build_world_items, code_token_ids, run_arrays, table_index  # noqa: E402
from looplens.v5.replay import SuffixEngine  # noqa: E402

OUT = ROOT / "results/pilot_v5/smoke"


def compare(a, b, items, idx):
    tab = table_index(items)[idx]
    pa = np.take_along_axis(a, tab, 1).argmax(1)
    pb = np.take_along_axis(b, tab, 1).argmax(1)
    la, lb = np.take_along_axis(a, tab, 1), np.take_along_axis(b, tab, 1)
    return {"n": int(len(idx)), "max_abs_logit_diff": float(np.abs(la - lb).max()),
            "median_abs_logit_diff": float(np.median(np.abs(la - lb))), "argmax_agree": float((pa == pb).mean()),
            "logit_scale_median": float(np.median(np.abs(lb)))}


def check_model(ad, doms, sites_edit, capture_sites, nw=8, ns="confirm4", tag=""):
    cid = code_token_ids(ad.tok)
    res = {}
    for d in doms:
        items, _ = build_world_items(ad.tok, d, "T2", ns, range(nw))
        n = len(items)
        idx = np.arange(n)
        t0 = time.time()
        eng = SuffixEngine(ad, items, cid)
        torch.cuda.synchronize()
        r = {"prefix_build_sec": time.time() - t0, "cache_gb": eng.cache_gb, "max_prefixes_per_world": eng.n_world_prefixes,
             "suffix_len": [int(eng.slen.min()), int(eng.slen.max())], "prefix_len": [int(eng.Lp.min()), int(eng.Lp.max())],
             "multi_token_query": int(sum(it["qspan"][1] - it["qspan"][0] > 1 for it in items))}
        full, capf = run_arrays(ad, items, idx, [""] * n, code_ids=cid, batch_size=256,
                                capture_sites=capture_sites, capture_pos=np.array([[it["qpos"]] for it in items]))
        rep, capr = eng.run(idx, "", capture_sites=capture_sites)
        r["clean"] = compare(rep, full, items, idx)
        r["state_max_rel_diff"] = {s: float((np.abs(capr[s] - capf[s][:, 0]).max(1) / np.abs(capf[s][:, 0]).max(1)).max())
                                   for s in capture_sites}
        H = {s: capf[s][:, 0].astype(np.float64) for s in capture_sites}
        part = np.array([it["partner"] for it in items])
        rng = np.random.default_rng(0)
        for s in sites_edit:
            src = sites_edit[s]
            dsrc = H[src][part] - H[src]
            t = H[s][part] - H[s]
            C = np.linalg.norm(t, axis=1, keepdims=True) * dsrc / np.linalg.norm(dsrc, axis=1, keepdims=True).clip(1e-9)
            Z = rng.standard_normal(t.shape)
            Z *= np.linalg.norm(t, axis=1, keepdims=True) / np.linalg.norm(Z, axis=1, keepdims=True)
            for name, D in (("target", t), ("C", C), ("random", Z)):
                V = (H[s] + D).astype(np.float32)
                f, _ = run_arrays(ad, items, idx, [s] * n, values=V, code_ids=cid, batch_size=256)
                g0, _ = eng.run(idx, [s] * n, V)   # full suffix replay (no start-state cache yet for s)
                eng.prepare_site(s)
                g, _ = eng.run(idx, [s] * n, V)    # replay from the cached start states at s
                del eng.start[s]
                r[f"edit_{s}_{name}"] = compare(g, f, items, idx)
                r[f"edit_{s}_{name}"]["slow_vs_full"] = compare(g0, f, items, idx)
                tab = table_index(items)
                tc = np.array([it["table"].index(it["target_code"]) for it in items])
                r[f"edit_{s}_{name}"]["success_full"] = float((np.take_along_axis(f, tab, 1).argmax(1) == tc).mean())
                r[f"edit_{s}_{name}"]["success_replay"] = float((np.take_along_axis(g, tab, 1).argmax(1) == tc).mean())
        # throughput: 10k edited runs per site and batch size (fast path)
        R = 10000
        ii = rng.integers(0, n, R)
        for s in sites_edit:
            eng.prepare_site(s)
            V = (H[s][ii] + rng.standard_normal((R, ad.d)) * 0.01).astype(np.float32)
            for bs in (1024, 2048, 4096):
                torch.cuda.synchronize()
                t0 = time.time()
                eng.run(ii, [s] * R, V, batch_size=bs)
                torch.cuda.synchronize()
                r[f"replay_runs_per_sec_{s}_bs{bs}"] = R / (time.time() - t0)
        s = list(sites_edit)[0]
        V = (H[s][ii] + rng.standard_normal((R, ad.d)) * 0.01).astype(np.float32)
        torch.cuda.synchronize()
        t0 = time.time()
        run_arrays(ad, items, ii[:4000], [s] * 4000, values=V[:4000], code_ids=cid, batch_size=1024)
        torch.cuda.synchronize()
        r["full_runs_per_sec"] = 4000 / (time.time() - t0)
        r["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        res[d] = (r, items, eng, H, cid)
        print(tag, d, json.dumps({k: v for k, v in r.items()}, default=str)[:3000], flush=True)
    return res


def main():
    from looplens.models.ouro_adapter import environment_record
    which = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    if which == "ouro":
        from looplens.models.ouro_adapter import OuroAdapter
        from v4_jacobian import grads, margin_rows
        ad = OuroAdapter()
        res = check_model(ad, ["weekday", "month"], {"it3_post": "it1_post", "it1_post": "it3_post", "it3_L12": "it1_L12"},
                          ["it1_post", "it2_post", "it3_post", "it1_L12", "it3_L12"], tag="ouro")
        for d, (r, items, eng, H, cid) in res.items():
            valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])[:48]
            part = np.array([items[i]["partner"] for i in valid])
            own, oth = margin_rows(items, valid)
            for loop in (1, 3):
                s = f"it{loop}_post"
                Hs = H[s][valid][:, None] + np.array([0, .5, 1.0])[None, :, None] * (H[s][part] - H[s][valid])[:, None]
                torch.cuda.synchronize()
                t0 = time.time()
                G4, M4, _, _ = grads(ad, items, valid, loop, Hs, cid)
                torch.cuda.synchronize()
                t4 = time.time() - t0
                t0 = time.time()
                G5, M5 = eng.margin_grads(valid, s, Hs, own, oth)
                torch.cuda.synchronize()
                t5 = time.time() - t0
                a, b = G4.reshape(-1, G4.shape[-1]).astype(np.float64), G5.reshape(-1, G5.shape[-1]).astype(np.float64)
                c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                rows = G4.shape[0] * G4.shape[1] * G4.shape[2]
                r[f"grad_loop{loop}"] = {"cos_median": float(np.median(c)), "cos_min": float(c.min()),
                                         "norm_ratio_median": float(np.median(np.linalg.norm(b, axis=1) / np.linalg.norm(a, axis=1))),
                                         "margin_max_abs_diff": float(np.abs(M4 - M5).max()),
                                         "v4_rows_per_sec": rows / t4, "replay_rows_per_sec": rows / t5}
                print(d, loop, r[f"grad_loop{loop}"], flush=True)
            info[d] = r
    elif which in ("qwen", "qwen32"):
        from looplens.v2.dense import DenseAdapter
        ad = DenseAdapter(dtype=torch.float32 if which == "qwen32" else torch.bfloat16)
        res = check_model(ad, ["weekday", "month"], {"it1_L14": "it1_L07", "it1_L07": "it1_L14", "it1_L11": "it1_L04"},
                          ["it1_L04", "it1_L07", "it1_L11", "it1_L14"], tag="qwen")
        for d, (r, items, eng, H, cid) in res.items():
            valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])[:32]
            part = np.array([items[i]["partner"] for i in valid])
            from v4_jacobian import margin_rows
            own, oth = margin_rows(items, valid)
            s = "it1_L14"
            Hs = H[s][valid][:, None] + np.array([0, .5, 1.0])[None, :, None] * (H[s][part] - H[s][valid])[:, None]
            G5, M5 = eng.margin_grads(valid, s, Hs, own, oth)
            # finite-difference check of the replay VJP (FP32 not available here: relative check in BF16 with large eps)
            v = np.random.default_rng(1).standard_normal(Hs[:, :1].shape)
            v /= np.linalg.norm(v, axis=-1, keepdims=True)
            eps = (1e-3 if which == "qwen32" else 0.02) * np.linalg.norm(Hs[:, :1], axis=-1, keepdims=True)
            _, Mp = eng.margin_grads(valid, s, Hs[:, :1] + eps * v, own, oth)
            _, Mm = eng.margin_grads(valid, s, Hs[:, :1] - eps * v, own, oth)
            fd = (Mp - Mm)[:, 0] / (2 * eps[:, 0])
            an = np.einsum("nkd,nd->nk", G5[:, 0].astype(np.float64), v[:, 0])
            r["grad_fd_corr"] = float(np.corrcoef(fd.ravel(), an.ravel())[0, 1])
            info[d] = r
    elif which == "o26":
        from looplens.models.ouro_adapter import OuroAdapter
        ad = OuroAdapter(model_id="ByteDance/Ouro-2.6B", revision="1ed04250da1a9936042725d302e81c8fa2ab5abd")
        res = check_model(ad, ["weekday", "month"], {"it3_post": "it1_post", "it1_post": "it3_post"},
                          ["it1_post", "it3_post"], nw=6, tag="o26")
        info = {d: v[0] for d, v in res.items()}
    dense = getattr(ad, "is_dense", False)
    info["env"] = {**environment_record(None if dense else ad), "model_id": ad.model_id, "model_revision": ad.revision}
    (OUT / f"smoke_{which}.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", flush=True)


if __name__ == "__main__":
    main()
