"""Pilot v2 shared machinery: fast instrumented forward, array-based batched runs, vectorised
codebook scoring, world/item construction for arbitrary namespaces.

The fast forward calls the Ouro core and applies ``lm_head`` only at the answer position of each
row: logits = lm_head(post-norm of the final loop), i.e. exactly the ``exit_at_step=T-1`` path of
``OuroForCausalLM.forward`` (verified against ``OuroAdapter.forward`` in scripts/v2_smoke.py).
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np
import torch

from ..data.codebook import CODES, make_world, query_items
from ..data.templates import CLASSES
from ..models.loop_hooks import Capture, Intervention, parse_site

GROUPS = {"post": ["it1_post", "it2_post", "it3_post", "it4_post"],
          "L12": ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]}
EDIT_SITES = GROUPS["post"] + GROUPS["L12"]


# ----------------------------------------------------------------------------- items
def build_world_items(tok, domain, template, namespace, ks):
    items, worlds = [], []
    for k in ks:
        w = make_world(domain, namespace, k)
        worlds.append(w)
        its = query_items(w, template, tok)
        for it in its:
            it["table"] = sorted(w["mapping"].values())
            it["k"] = int(k)
        items += its
    link_partners(items)
    return items, worlds


def link_partners(items, key_field="query", target_field="target"):
    key = {(it["world_id"], it[key_field]): i for i, it in enumerate(items)}
    for i, it in enumerate(items):
        j = key[(it["world_id"], it[target_field])]
        it["partner"] = j
        it["valid_pair"] = (it["qpos"] == items[j]["qpos"] and len(it["ids"]) == len(items[j]["ids"])
                            and it["ids"][:it["qpos"]] == items[j]["ids"][:it["qpos"]])
    return key


def worlds_hash(worlds):
    s = json.dumps([[w["world_id"], w["mapping"], w["row_order"]] for w in worlds], sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()


def code_token_ids(tok, codes=CODES):
    ids = [tok.encode(" " + c) for c in codes]
    assert all(len(x) == 1 for x in ids)
    return [x[0] for x in ids]


# ----------------------------------------------------------------------------- forward
@torch.no_grad()
def fast_forward(ad, batch, interventions=(), capture=None, logit_pos=None):
    if getattr(ad, "is_dense", False):
        return ad.dense_forward(batch, interventions, capture, logit_pos)
    ids = batch.input_ids.to(ad.device)
    am = batch.attention_mask.to(ad.device)
    with ad.hooks.instrument(interventions, capture):
        out, hs_list, _ = ad.core(input_ids=ids, attention_mask=am, use_cache=False)
        counts = ad.hooks.check_counts()
    assert counts["ok"], counts
    for iv in interventions:
        assert iv.fired == 1, f"intervention at {iv.site} fired {iv.fired} times"
    lp = (batch.last_pos if logit_pos is None else logit_pos).to(ad.device)
    h = hs_list[ad.T - 1][torch.arange(len(lp), device=ad.device), lp]
    return ad.model.lm_head(h).float()


def run_arrays(ad, items, item_idx, sites, values=None, pos=None, code_ids=None, batch_size=512,
               capture_sites=(), capture_pos=None, return_full_logits=False):
    """Array-based runs. item_idx [R]; sites [R] (str, '' = clean run); values [R, d] float32
    (replace mode); pos [R] edit position (default item qpos). capture_pos: [R, K] positions.
    Returns code logits [R, len(code_ids)] (or full vocab), captures {site: [R, K, d]}."""
    R = len(item_idx)
    item_idx = np.asarray(item_idx)
    if pos is None:
        pos = np.array([items[i]["qpos"] for i in item_idx])
    lens = np.array([len(items[i]["ids"]) for i in item_idx])
    order = np.argsort(lens, kind="stable")
    nout = len(code_ids) if code_ids is not None else ad.model.config.vocab_size
    out_logits = np.zeros((R, nout), np.float32)
    caps = {s: None for s in capture_sites}
    cid = torch.tensor(code_ids, device=ad.device) if code_ids is not None else None
    for b0 in range(0, R, batch_size):
        bidx = order[b0:b0 + batch_size]
        batch = ad.collate([items[item_idx[i]]["ids"] for i in bidx])
        by_site = defaultdict(list)
        for row, i in enumerate(bidx):
            if sites[i]:
                by_site[sites[i]].append(row)
        ivs = []
        for s, rows in by_site.items():
            rr = np.array(rows)
            ivs.append(Intervention(parse_site(s), torch.as_tensor(rr), torch.as_tensor(pos[bidx[rr]]), "replace",
                                    value=torch.as_tensor(values[bidx[rr]], dtype=torch.float32)))
        cap = None
        if capture_sites:
            cap = Capture([parse_site(s) for s in capture_sites], torch.as_tensor(capture_pos[bidx]))
        lg = fast_forward(ad, batch, ivs, cap)
        out_logits[bidx] = (lg[:, cid] if cid is not None else lg).cpu().numpy()
        if cap is not None:
            for s in capture_sites:
                v = cap.out[s].numpy()
                if caps[s] is None:
                    caps[s] = np.zeros((R,) + v.shape[1:], np.float32)
                caps[s][bidx] = v
    return out_logits, caps


# ----------------------------------------------------------------------------- scoring
def table_index(items, vocab=CODES):
    return np.array([[vocab.index(c) for c in it["table"]] for it in items])


def score_codebook(items, item_idx, code_logits, clean_logits, target_code=None, vocab=CODES):
    """Vectorised version of v1 codebook_eval.score_runs (argmax restricted to the world's table).
    target_code: optional per-run override of the success target (default the item's target code)."""
    item_idx = np.asarray(item_idx)
    tab = table_index(items, vocab)                # [n_items, C]
    T = tab[item_idx]                              # [R, C]
    lg = np.take_along_axis(code_logits, T, 1)
    lg0 = np.take_along_axis(clean_logits[item_idx], T, 1)
    tabcodes = [it["table"] for it in items]
    tc = [items[i]["target_code"] for i in item_idx] if target_code is None else list(target_code)
    ti = np.array([tabcodes[i].index(c) for i, c in zip(item_idx, tc)])
    si = np.array([tabcodes[i].index(items[i]["code"]) for i in item_idx])
    ar = np.arange(len(item_idx))
    pred = lg.argmax(1)
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    p0 = np.exp(lg0 - lg0.max(1, keepdims=True)); p0 /= p0.sum(1, keepdims=True)
    margin = lg[ar, ti] - lg[ar, si]
    margin0 = lg0[ar, ti] - lg0[ar, si]
    # clean gates
    clean_pred = np.take_along_axis(clean_logits, tab, 1).argmax(1)
    own = np.array([tabcodes[i].index(items[i]["code"]) for i in range(len(items))])
    clean_ok = clean_pred == own
    partner = np.array([items[i]["partner"] for i in range(len(items))])
    pred_code = [tabcodes[i][k] for i, k in zip(item_idx, pred)]
    return {"success": pred == ti, "retain_source": pred == si, "unrelated": (pred != ti) & (pred != si),
            "pred_code": np.array(pred_code), "target_prob": p[ar, ti], "target_prob_change": p[ar, ti] - p0[ar, ti],
            "margin": margin, "margin_change": margin - margin0,
            "clean_src_ok": clean_ok[item_idx], "clean_cf_ok": clean_ok[partner[item_idx]],
            "eligible": clean_ok[item_idx] & clean_ok[partner[item_idx]]}


# ----------------------------------------------------------------------------- editors / readers
def apply_editor(ed, H):
    H = np.asarray(H, np.float64)
    return H + ((H - ed["mx"]) @ ed["left"]) @ ed["right"] + ed["my"]


def editor_delta(ed, H):
    H = np.asarray(H, np.float64)
    return ((H - ed["mx"]) @ ed["left"]) @ ed["right"] + ed["my"]


def reader_predict(rd, V):
    V = torch.as_tensor(np.asarray(V), dtype=torch.float64)
    sc = (V - torch.as_tensor(rd["xm"])) @ torch.as_tensor(rd["W"]) + torch.as_tensor(rd["ym"])
    return sc.argmax(1).numpy()


def rownorm(X):
    return np.linalg.norm(X, axis=1)


def rowcos(A, B):
    return (A * B).sum(1) / (rownorm(A) * rownorm(B) + 1e-12)
