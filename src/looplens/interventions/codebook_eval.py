"""Shared Stage-4 machinery: test items, clean pass, edit-vector construction and scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data.codebook import CODES, make_world, query_items
from ..data.templates import CLASSES
from .runner import code_token_ids, run_items

EDIT_SITES = ["it1_post", "it2_post", "it3_post", "it4_post", "it1_L12", "it2_L12", "it3_L12", "it4_L12"]
GROUP = {s: ("post" if s.endswith("post") else "L12") for s in EDIT_SITES}
ALL20 = [f"it{t}_{s}" for t in (1, 2, 3, 4) for s in ("L06", "L12", "L18", "L24", "post")]


def apply_editor(ed, H):
    H = np.asarray(H, np.float64)
    return H + ((H - ed["mx"]) @ ed["left"]) @ ed["right"] + ed["my"]


def build_items(tok, domain, template, namespace="test", n_worlds=300):
    items = []
    for k in range(n_worlds):
        w = make_world(domain, namespace, k)
        its = query_items(w, template, tok)
        for it in its:
            it["table"] = sorted(w["mapping"].values())
            for j in range(it["last"] - it["qpos"] + 1):
                it[f"q{j}"] = it["qpos"] + j
        items += its
    key = {(it["world_id"], it["query"]): i for i, it in enumerate(items)}
    for i, it in enumerate(items):
        j = key[(it["world_id"], it["target"])]
        it["partner"] = j
        it["valid_pair"] = (it["qpos"] == items[j]["qpos"] and len(it["ids"]) == len(items[j]["ids"])
                            and it["ids"][:it["qpos"]] == items[j]["ids"][:it["qpos"]])
    return items


def clean_pass(ad, items, sites=EDIT_SITES, suffix_sites=("it1_post", "it2_post")):
    cid = code_token_ids(ad.tok, CODES)
    runs = [{"item": i, "site": None} for i in range(len(items))]
    cl, caps, _ = run_items(ad, items, runs, cid, capture_sites=sites)
    nq = {it["last"] - it["qpos"] for it in items}
    assert len(nq) == 1, nq
    keys = tuple(f"q{j}" for j in range(nq.pop() + 1))
    _, scaps, _ = run_items(ad, items, runs, cid, capture_sites=suffix_sites, capture_pos_keys=keys)
    return cid, cl, {s: caps[s][:, 0] for s in sites}, scaps, keys


def table_scores(code_logits, item):
    sub = [CODES.index(c) for c in item["table"]]
    lg = code_logits[sub]
    p = np.exp(lg - lg.max()); p /= p.sum()
    return item["table"], lg, p


def score_runs(items, runs, code_logits, clean_logits, meta_keys):
    """One record per run with the success metrics; clean gates from the clean logits."""
    clean_pred = {}
    recs = []
    for i, it in enumerate(items):
        tab, lg, p = table_scores(clean_logits[i], it)
        clean_pred[i] = tab[int(np.argmax(lg))]
    for k, r in enumerate(runs):
        it = items[r["item"]]
        tab, lg, p = table_scores(code_logits[k], it)
        tab0, lg0, p0 = table_scores(clean_logits[r["item"]], it)
        pred = tab[int(np.argmax(lg))]
        ti, si = tab.index(it["target_code"]), tab.index(it["code"])
        rec = {"world": it["world_id"], "query": it["query"], "target": it["target"], "code": it["code"],
               "target_code": it["target_code"], "pred": pred, "success": pred == it["target_code"],
               "retain_source": pred == it["code"],
               "unrelated": pred not in (it["code"], it["target_code"]),
               "target_prob": float(p[ti]), "target_prob_change": float(p[ti] - p0[ti]),
               "margin": float(lg[ti] - lg[si]), "margin_change": float((lg[ti] - lg[si]) - (lg0[ti] - lg0[si])),
               "clean_src_ok": clean_pred[r["item"]] == it["code"],
               "clean_cf_ok": clean_pred[it["partner"]] == items[it["partner"]]["code"]}
        for mk in meta_keys:
            rec[mk] = r.get(mk)
        recs.append(rec)
    df = pd.DataFrame(recs)
    df["eligible"] = df.clean_src_ok & df.clean_cf_ok
    return df


def readers_to_torch(fit, sites=ALL20, keys=("qpos", "last")):
    return {(s, k): (torch.as_tensor(fit["readers"][(s, k)]["W"]), torch.as_tensor(fit["readers"][(s, k)]["xm"]),
                     torch.as_tensor(fit["readers"][(s, k)]["ym"])) for s in sites for k in keys}
