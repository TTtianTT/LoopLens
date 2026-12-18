"""Pilot v5 run accumulator on the suffix-replay engine (v4 Runner4 semantics, lighter per-run record).

Per run: block, item, success (argmax over the world's table == target code), retain_source, margin (target - source
logit), margin_change (vs clean), eligible (clean source and counterfactual correct), pred, and the geometry of the
actually injected BF16 delta: n_delta, cos_t (vs the target delta t), rad (<delta, h>/|h|), bf16_cos.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..v2.core import score_codebook, table_index


class Runner5:
    def __init__(self, eng, items, clean_logits, out_dir, name, vocab, chunk=60000, bs=2048):
        self.eng, self.items, self.clean, self.vocab = eng, items, clean_logits, vocab
        self.out, self.name, self.chunk, self.bs = Path(out_dir), name, chunk, bs
        self.blocks, self.pending, self.recs = [], [], []
        self.npend = 0
        self.n_runs = 0
        self.t_inf = 0.0
        own = np.array([it["table"].index(it["code"]) for it in items])
        self.clean_ok = np.take_along_axis(clean_logits, table_index(items, vocab), 1).argmax(1) == own

    def add(self, meta, idx, H, delta, T, k=0):
        """meta must contain 'site'. idx: item indices; H: clean states at the site; delta: intended delta (float64);
        T: target delta (geometry reference)."""
        bid = len(self.blocks)
        self.blocks.append({**meta, "block": bid, "k": k, "n": len(idx)})
        self.pending.append(dict(bid=bid, idx=np.asarray(idx), H=H, D=delta, T=T, site=meta["site"]))
        self.npend += len(idx)
        if self.npend >= self.chunk:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        P = self.pending
        idx = np.concatenate([p["idx"] for p in P])
        H64 = np.concatenate([p["H"] for p in P])
        D64 = np.concatenate([p["D"] for p in P])
        T64 = np.concatenate([p["T"] for p in P])
        V = (H64 + D64).astype(np.float32)
        sites = np.concatenate([[p["site"]] * len(p["idx"]) for p in P])
        for s in np.unique(sites):
            self.eng.prepare_site(s)
        t0 = time.time()
        lg, _ = self.eng.run(idx, sites, V, batch_size=self.bs)
        self.t_inf += time.time() - t0
        dev = self.eng.dev
        geo = {k: [] for k in ("n_delta", "cos_t", "rad", "bf16_cos")}
        for s0 in range(0, len(idx), 8192):
            sl = slice(s0, s0 + 8192)
            h = torch.from_numpy(H64[sl]).to(dev)
            d_eff = torch.from_numpy(V[sl]).to(dev).to(torch.bfloat16).double() - h.float().double()
            d_int = torch.from_numpy(D64[sl]).to(dev)
            t = torch.from_numpy(T64[sl]).to(dev)
            nd = d_eff.norm(dim=1)
            geo["n_delta"].append(nd)
            geo["cos_t"].append((d_eff * t).sum(1) / (nd * t.norm(dim=1)).clamp_min(1e-300))
            geo["rad"].append((d_eff * h).sum(1) / h.norm(dim=1).clamp_min(1e-300))
            geo["bf16_cos"].append((d_eff * d_int).sum(1) / (nd * d_int.norm(dim=1)).clamp_min(1e-300))
        sc = score_codebook(self.items, idx, lg, self.clean, vocab=self.vocab)
        icf = np.array([self.items[i]["partner"] for i in idx])
        rec = {"block": np.concatenate([[p["bid"]] * len(p["idx"]) for p in P]).astype(np.int32),
               "item": idx.astype(np.int32), "world": np.array([self.items[i]["k"] for i in idx], np.int32),
               "success": sc["success"], "retain_source": sc["retain_source"],
               "eligible": self.clean_ok[idx] & self.clean_ok[icf],
               "margin": sc["margin"].astype(np.float32), "margin_change": sc["margin_change"].astype(np.float32)}
        rec.update({k: torch.cat(v).float().cpu().numpy() for k, v in geo.items()})
        df = pd.DataFrame(rec)
        df.insert(0, "run", np.arange(self.n_runs, self.n_runs + len(idx), dtype=np.int64))
        self.recs.append(df)
        self.n_runs += len(idx)
        self.pending, self.npend = [], 0
        print(f"  flushed {len(idx)} runs (total {self.n_runs}, {len(idx) / (time.time() - t0):.0f} runs/s)", flush=True)

    def save(self):
        self.flush()
        self.out.mkdir(parents=True, exist_ok=True)
        if self.recs:
            pd.concat(self.recs, ignore_index=True).to_parquet(self.out / f"{self.name}_runs.parquet", compression="zstd")
        pd.DataFrame(self.blocks).to_parquet(self.out / f"{self.name}_blocks.parquet")
