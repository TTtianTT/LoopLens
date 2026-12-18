"""Batched intervention runs for the codebook task.

A *run* is one forward pass of one prompt with at most one edit: (item index, site, value).
Rows of a batch may carry edits at different sites; one Intervention object per site.
Outputs: logits over all CODES at the final position, optional captured states, and optional
linear-reader scores computed on the GPU (to avoid storing full states).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..models.loop_hooks import Capture, Intervention, parse_site, site_name


def code_token_ids(tok, codes):
    ids = [tok.encode(" " + c) for c in codes]
    assert all(len(x) == 1 for x in ids)
    return [x[0] for x in ids]


@torch.no_grad()
def run_items(ad, items, runs, code_ids, capture_sites=(), capture_pos_keys=("qpos",), batch_size=192,
              readers=None, reader_sites=(), multi=None):
    """items: list of dicts with 'ids', 'qpos', 'last'.
    runs: list of dicts with 'item' (int), 'site' (str or None), 'value' (np [d] or None),
          optional 'mode' ('replace'|'add'), optional 'positions' (list of ints, multi-position replace with 'values').
    Returns code_logits [R, len(code_ids)], captures {site: [R, K, d]} (if capture_sites),
    reader scores {site: [R, K, C]} (if readers)."""
    R = len(runs)
    code_logits = np.zeros((R, len(code_ids)), np.float32)
    caps = {s: np.zeros((R, len(capture_pos_keys), ad.d), np.float32) for s in capture_sites}
    scores = {}
    order = np.argsort([len(items[r["item"]]["ids"]) for r in runs], kind="stable")
    for b0 in range(0, R, batch_size):
        bidx = order[b0:b0 + batch_size]
        batch = ad.collate([items[runs[i]["item"]]["ids"] for i in bidx])
        by_site = defaultdict(lambda: {"rows": [], "pos": [], "vals": [], "mode": None})
        for row, i in enumerate(bidx):
            r = runs[i]
            if r.get("site") is None:
                continue
            g = by_site[(r["site"], r.get("mode", "replace"))]
            if "positions" in r:
                for p, v in zip(r["positions"], r["values"]):
                    g["rows"].append(row); g["pos"].append(p); g["vals"].append(v)
            else:
                g["rows"].append(row); g["pos"].append(items[r["item"]]["qpos"]); g["vals"].append(r["value"])
        ivs = [Intervention(parse_site(s), torch.tensor(g["rows"]), torch.tensor(g["pos"]), mode,
                            value=torch.as_tensor(np.stack(g["vals"]), dtype=torch.float32))
               for (s, mode), g in by_site.items()]
        cap = None
        want_sites = list(capture_sites) + [s for s in reader_sites if s not in capture_sites]
        if want_sites:
            pos = torch.tensor([[items[runs[i]["item"]][k] for k in capture_pos_keys] for i in bidx])
            cap = Capture([parse_site(s) for s in want_sites if s != "emb"], pos)
        out = ad.forward(batch, ivs, capture=cap)
        code_logits[bidx] = out["logits"][:, code_ids].numpy()
        if cap is not None:
            for s in capture_sites:
                caps[s][bidx] = cap.out[s].numpy()
            if readers is not None:
                for s in reader_sites:
                    h = cap.out[s]  # [B, K, d]
                    for k, key in enumerate(capture_pos_keys):
                        W, xm, ym = readers[(s, key)]
                        sc = ((h[:, k].double() - xm) @ W + ym).float().numpy()
                        scores.setdefault((s, key), np.zeros((R, W.shape[1]), np.float32))[bidx] = sc
    return code_logits, caps, scores
