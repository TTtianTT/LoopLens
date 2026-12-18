"""Pilot v5 codebook worlds: the v1 T2 letter-code worlds plus disjoint output-code vocabularies, the T1/T3 templates and
class subsets (Stage 31). With codeset 'letters' and all classes, worlds are identical to data.codebook.make_world."""
from __future__ import annotations

import hashlib
import json
import random

from ..data.codebook import CODES, NOUN, TEMPLATES, make_world, render
from ..data.templates import CLASSES, successor_map
from ..v2.core import link_partners

CODESETS = {
    "letters": CODES,
    # disjoint from the letter codes; every code is one token with a leading space for Ouro and Qwen tokenizers
    "words": ["cat", "dog", "sun", "box", "car", "pen", "cup", "hat", "map", "key", "egg", "bed", "bag", "fox", "owl",
              "ant", "bee", "cow", "pig", "rat", "jar", "oak", "tea"],
    "lower": list("bcdfghjklmnpqrstvwxyz"),
}


def make_world_v5(domain, ns, k, codeset="letters", classes=None):
    if codeset == "letters" and classes is None:
        return make_world(domain, ns, k)
    cls = list(classes) if classes is not None else CLASSES[domain]
    tag = "" if classes is None else "/" + ",".join(cls)
    rng = random.Random(f"looplens-v5/{codeset}{tag}/{ns}/{domain}/{k}")
    codes = rng.sample(CODESETS[codeset], len(cls))
    order = cls[:]
    rng.shuffle(order)
    return {"world_id": f"{ns}-{domain}-{k:04d}", "domain": domain, "mapping": dict(zip(cls, codes)), "row_order": order,
            "codeset": codeset}


def query_items_v5(world, template, tok, classes=None):
    """One item per class in the world; target = domain successor if it is in the world (else no valid pair)."""
    succ = successor_map(world["domain"])
    cls = list(world["mapping"])
    items = []
    for c in cls:
        prefix, text = render(world, template, c)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        a, b = len(prefix), len(prefix) + len(c)
        span = [i for i, (x, y) in enumerate(offs) if x < b and y > a and y > x]
        tgt = succ[c] if succ[c] in world["mapping"] else None
        items.append({"world_id": world["world_id"], "query": c, "target": tgt if tgt else c,
                      "code": world["mapping"][c], "target_code": world["mapping"][tgt if tgt else c],
                      "text": text, "ids": ids, "qpos": span[-1], "qspan": [span[0], span[-1] + 1],
                      "last": len(ids) - 1, "template": template, "has_target": tgt is not None})
    return items


def build_items(tok, domain, template, ns, ks, codeset="letters", classes=None):
    """classes: None (all), a list (same subset for every world) or a callable k -> list (per-world subset)."""
    items, worlds = [], []
    for k in ks:
        w = make_world_v5(domain, ns, k, codeset, classes(k) if callable(classes) else classes)
        worlds.append(w)
        its = query_items_v5(w, template, tok)
        for it in its:
            it["table"] = sorted(w["mapping"].values())
            it["k"] = int(k)
            it["codeset"] = codeset
        items += its
    link_partners(items)
    for it in items:
        it["valid_pair"] = bool(it["valid_pair"] and it["has_target"])
    return items, worlds


def worlds_hash(worlds):
    s = json.dumps([[w["world_id"], w["mapping"], w["row_order"]] for w in worlds], sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()


def code_ids(tok, codeset="letters"):
    ids = [tok.encode(" " + c) for c in CODESETS[codeset]]
    assert all(len(x) == 1 for x in ids), codeset
    return [x[0] for x in ids]


__all__ = ["CODESETS", "NOUN", "TEMPLATES", "build_items", "code_ids", "make_world_v5", "worlds_hash"]


def world_sig(w):
    return (tuple(sorted(w["mapping"].items())), tuple(w["row_order"]))


def unique_ks(domain, ns, n, classes=None, codeset="letters", exclude=frozenset()):
    """First n world indices k of (domain, ns) whose worlds are pairwise distinct and not in `exclude` (signatures).
    Needed for small class subsets (Stage 31), where random worlds collide by chance."""
    ks, seen, k = [], set(exclude), 0
    while len(ks) < n:
        w = make_world_v5(domain, ns, k, codeset, classes(k) if callable(classes) else classes)
        s = world_sig(w)
        if s not in seen:
            seen.add(s)
            ks.append(k)
        k += 1
    return ks, seen
