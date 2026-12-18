"""Pilot v4 run accumulator. Like the v3 Runner, plus per-run geometry of the *actually injected* BF16 delta
relative to the clean state h, the target delta t and span(h, t), and the downstream RMSNorm view
n(x) = w * x / rms(x) with w = input_layernorm weight of the layer that next reads the edited state.

Per run (float32): n_h, n_t, n_delta, n_post (|h + delta|), rad (<delta, h>/|h|), cos_t, cos_h, dist_t (|delta - t|),
resid (|(I - P_S) delta|), raw_cos_cf (cos(h + delta, h + t)), rn_cos_cf (cos(n(h+delta), n(h+t))),
rn_move (|n(h+delta) - n(h)| / |n(h+t) - n(h)|), rn_dist (|n(h+delta) - n(h+t)| / |n(h+t) - n(h)|),
rms_ratio (rms(h+delta)/rms(h)), bf16_norm_ratio, bf16_cos (actual vs intended delta), plus causal scores.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.codebook import CODES
from ..v2.core import run_arrays, score_codebook, table_index


def next_norm(ad, site):
    """RMSNorm that next reads the state written at `site` (post: layer 1 of the next loop; L12: layer 13)."""
    a, b = site.split("_")
    layer = ad.hooks.layers[0] if b == "post" else ad.hooks.layers[int(b[1:])]
    ln = layer.input_layernorm
    return ln.weight.detach().double(), float(ln.variance_epsilon)


def _geometry(h, d_int, d_eff, t, w, eps):
    """All inputs float64 GPU tensors [n, d]."""
    def nrm(x):
        return x.norm(dim=1)

    def cs(a, b):
        return (a * b).sum(1) / (nrm(a) * nrm(b)).clamp_min(1e-300)

    def rn(x):
        return w * x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + eps)

    nh = nrm(h)
    q1 = h / nh[:, None]
    tp = t - (t * q1).sum(1, keepdim=True) * q1
    q2 = tp / nrm(tp).clamp_min(1e-300)[:, None]
    pr = (d_eff * q1).sum(1, keepdim=True) * q1 + (d_eff * q2).sum(1, keepdim=True) * q2
    x, xc, x0 = h + d_eff, h + t, h
    nx, nxc, nx0 = rn(x), rn(xc), rn(x0)
    den = nrm(nxc - nx0).clamp_min(1e-300)
    rms = lambda z: z.pow(2).mean(1).sqrt()  # noqa: E731
    return {"n_h": nh, "n_t": nrm(t), "n_delta": nrm(d_eff), "n_post": nrm(x), "rad": (d_eff * q1).sum(1),
            "cos_t": cs(d_eff, t), "cos_h": cs(d_eff, h), "dist_t": nrm(d_eff - t), "resid": nrm(d_eff - pr),
            "raw_cos_cf": cs(x, xc), "rn_cos_cf": cs(nx, nxc), "rn_move": nrm(nx - nx0) / den,
            "rn_dist": nrm(nx - nxc) / den, "rms_ratio": rms(x) / rms(x0),
            "bf16_norm_ratio": nrm(d_eff) / nrm(d_int).clamp_min(1e-300), "bf16_cos": cs(d_eff, d_int)}


class Runner4:
    def __init__(self, ad, items, cid, clean_logits, out_dir, name, chunk=48000, bs=1024):
        self.ad, self.items, self.cid, self.clean = ad, items, cid, clean_logits
        self.out, self.name, self.chunk, self.bs = Path(out_dir), name, chunk, bs
        self.blocks, self.checks, self.pending, self.recs, self.logits = [], [], [], [], []
        self.npend = 0
        self.n_runs = 0
        self.t_inf = 0.0
        self.norms = {}
        own = np.array([it["table"].index(it["code"]) for it in items])
        self.clean_ok = np.take_along_axis(clean_logits, table_index(items), 1).argmax(1) == own

    def add(self, meta, idx, H, delta, T, k=0, chk=None, tcode=None, icf=None, case=None, keep_logits=False):
        """meta must contain 'site'. idx: recipient item indices; H: clean states at the site; delta: intended delta
        (float64); T: target delta for geometry; tcode: per-run success target code (default item target);
        icf: per-run index of the counterfactual item (default partner); case: per-run case id."""
        bid = len(self.blocks)
        n = len(idx)
        self.blocks.append({**meta, "block": bid, "k": k, "n": n})
        if chk is not None:
            self.checks.append({**meta, "k": k, **chk})
        self.pending.append(dict(bid=bid, idx=np.asarray(idx), H=H, D=delta, T=T, site=meta["site"],
                                 tcode=tcode, icf=icf, case=case, keep=keep_logits))
        self.npend += n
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
        items = self.items
        tcode = np.concatenate([p["tcode"] if p["tcode"] is not None else [items[i]["target_code"] for i in p["idx"]]
                                for p in P])
        icf = np.concatenate([p["icf"] if p["icf"] is not None else [items[i]["partner"] for i in p["idx"]] for p in P])
        case = np.concatenate([p["case"] if p["case"] is not None else np.full(len(p["idx"]), -1) for p in P])
        t0 = time.time()
        lg, _ = run_arrays(self.ad, items, idx, sites, values=V, code_ids=self.cid, batch_size=self.bs)
        self.t_inf += time.time() - t0
        dev = self.ad.device
        geo = {}
        for s in np.unique(sites):
            if s not in self.norms:
                self.norms[s] = next_norm(self.ad, s)
        for s0 in range(0, len(idx), 4096):
            sl = slice(s0, s0 + 4096)
            h = torch.from_numpy(H64[sl]).to(dev)
            h32 = h.float()
            v = torch.from_numpy(V[sl]).to(dev)
            d_eff = v.to(torch.bfloat16).double() - h32.double()  # the hook writes bf16(float32(h + delta)); h is bf16-exact
            d_int = torch.from_numpy(D64[sl]).to(dev)
            t = torch.from_numpy(T64[sl]).to(dev)
            ss = sites[sl]
            out = {}
            for s in np.unique(ss):
                m = torch.from_numpy(np.where(ss == s)[0]).to(dev)
                w, eps = self.norms[s]
                g = _geometry(h[m], d_int[m], d_eff[m], t[m], w.to(dev), eps)
                for kk, vv in g.items():
                    out.setdefault(kk, torch.zeros(len(ss), dtype=torch.float64, device=dev))[m] = vv
            for kk, vv in out.items():
                geo.setdefault(kk, []).append(vv.float().cpu().numpy())
        sc = score_codebook(items, idx, lg, self.clean, target_code=list(tcode))
        cok = self.clean_ok
        rec = {"block": np.concatenate([[p["bid"]] * len(p["idx"]) for p in P]).astype(np.int32),
               "item": idx.astype(np.int32), "item_cf": icf.astype(np.int32), "case": case.astype(np.int32),
               "success": sc["success"], "retain_source": sc["retain_source"], "unrelated": sc["unrelated"],
               "eligible": cok[idx] & cok[icf],
               "pred": np.array([CODES.index(c) for c in sc["pred_code"]], np.int8),
               "margin": sc["margin"].astype(np.float32), "margin_change": sc["margin_change"].astype(np.float32),
               "target_prob_change": sc["target_prob_change"].astype(np.float32)}
        rec.update({k: np.concatenate(v) for k, v in geo.items()})
        df = pd.DataFrame(rec)
        keep = np.concatenate([[p["keep"]] * len(p["idx"]) for p in P])
        if keep.any():
            self.logits.append((np.arange(self.n_runs, self.n_runs + len(idx))[keep], lg[keep].astype(np.float16)))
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
        pd.DataFrame(self.checks).to_csv(self.out / f"{self.name}_checks.csv", index=False)
        if self.logits:
            np.savez_compressed(self.out / f"{self.name}_logits.npz", run=np.concatenate([a for a, _ in self.logits]),
                                code_logits=np.concatenate([b for _, b in self.logits]))
