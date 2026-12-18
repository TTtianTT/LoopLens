"""Pilot v2 smoke test (GPU): fast-forward equivalence vs the v1 audited forward, identity edits,
and throughput of array-based codebook runs at several batch sizes."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402
from looplens.v2.core import EDIT_SITES, build_world_items, code_token_ids, fast_forward, run_arrays  # noqa: E402

OUT = ROOT / "results/pilot_v2"
OUT.mkdir(parents=True, exist_ok=True)
T = "T2"
t0 = time.time()
ad = OuroAdapter()
cid = code_token_ids(ad.tok)
rep = {"env": environment_record(ad)}
for d in ["weekday", "month"]:
    items, _ = build_world_items(ad.tok, d, T, "test", range(8))
    b = ad.collate([it["ids"] for it in items[:64]])
    ref = ad.forward(b)["logits"][:, cid].numpy()
    fast = fast_forward(ad, b)[:, cid].cpu().numpy()
    rep[f"{d}_fast_vs_official_maxdiff"] = float(np.abs(ref - fast).max())
    n = len(items)
    cl, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=EDIT_SITES,
                          capture_pos=np.array([[it["qpos"]] for it in items]))
    # identity replace at every edit site must reproduce clean logits (up to batch composition)
    idl = []
    for s in EDIT_SITES:
        lg, _ = run_arrays(ad, items, np.arange(n), [s] * n, values=caps[s][:, 0], code_ids=cid)
        idl.append(float(np.abs(lg - cl).max()))
    rep[f"{d}_identity_replace_maxdiff"] = max(idl)
    # throughput
    R = 6000
    rng = np.random.default_rng(0)
    ii = rng.integers(0, n, R)
    ss = [EDIT_SITES[k % 6] for k in range(R)]
    V = caps["it1_post"][ii, 0] + rng.normal(size=(R, ad.d)).astype(np.float32)
    for bs in (256, 512, 1024):
        torch.cuda.synchronize(); t1 = time.time()
        run_arrays(ad, items, ii, ss, values=V, code_ids=cid, batch_size=bs)
        torch.cuda.synchronize()
        rep[f"{d}_runs_per_s_bs{bs}"] = R / (time.time() - t1)
    rep[f"{d}_prompt_len"] = len(items[0]["ids"])
    print(d, {k: v for k, v in rep.items() if k.startswith(d)}, flush=True)
rep["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
rep["sec"] = time.time() - t0
(OUT / "smoke_v2.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
