"""Batched state extraction at selected sites/positions into float32 memmaps."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..models.loop_hooks import Capture, site_name

POST_SITES = [(t, "post") for t in (1, 2, 3, 4)]
ALL20 = [(t, s) for t in (1, 2, 3, 4) for s in (6, 12, 18, 24, "post")]
SITE_NAMES = ["emb"] + [site_name(s) for s in ALL20]


def extract_states(ad, texts: Sequence[str], positions: np.ndarray, out_path: Path, sites=ALL20,
                   batch_size: int = 128, logit_token_ids: Sequence[int] | None = None, expected_ids=None,
                   ids_list=None):
    """positions: int array [N, K]. Writes memmap [S+1, N, K, d] (S sites + input embedding)
    and returns dict with optional class logits [N, C] at the last real token."""
    out_path = Path(out_path)
    done = out_path.with_suffix(".done.json")
    if done.exists():
        return json.loads(done.read_text())
    N, K = positions.shape
    names = ["emb"] + [site_name(s) for s in sites]
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(len(names), N, K, ad.d))
    ids_all = [list(x) for x in ids_list] if ids_list is not None else [ad.tok.encode(t) for t in texts]
    if expected_ids is not None:
        for a, b in zip(ids_all, expected_ids):
            assert a == b
    order = np.argsort([len(x) for x in ids_all], kind="stable")
    class_logits = np.zeros((N, len(logit_token_ids)), np.float32) if logit_token_ids is not None else None
    t0 = time.time()
    E = ad.core.embed_tokens.weight
    for b0 in range(0, N, batch_size):
        idx = order[b0:b0 + batch_size]
        batch = ad.collate([ids_all[i] for i in idx])
        pos = torch.as_tensor(positions[idx], dtype=torch.long)
        assert (pos < batch.lengths.view(-1, 1)).all()
        cap = Capture(list(sites), pos)
        out = ad.forward(batch, capture=cap)
        tok_at = torch.gather(batch.input_ids, 1, pos.clamp(min=0))
        mm[0, idx] = E[tok_at.to(E.device)].float().cpu().numpy()
        for si, s in enumerate(sites):
            mm[si + 1, idx] = cap.out[site_name(s)].numpy()
        if class_logits is not None:
            class_logits[idx] = out["logits"][:, list(logit_token_ids)].numpy()
    mm.flush()
    del mm
    info = {"N": N, "K": K, "sites": names, "sec": time.time() - t0, "path": str(out_path)}
    if class_logits is not None:
        np.save(out_path.with_suffix(".class_logits.npy"), class_logits)
    done.write_text(json.dumps(info))
    return info
