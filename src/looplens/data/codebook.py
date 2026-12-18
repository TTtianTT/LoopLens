"""Stage-4 codebook lookup worlds.

Each world draws an independent random bijection class -> code letter and an independent random
row order (design adapted from ESEP round29/lib29.py ``codebooks``; codes exclude A, I, O).
The query prompt mentions one class; the model must output that class's code. World ids live in
disjoint namespaces: calibration / editor-train / test.
"""
from __future__ import annotations

import random

from .templates import CLASSES, successor_map

CODES = list("BCDEFGHJKLMNPQRSTUVWXYZ")
NOUN = {"weekday": "day", "month": "month", "integer": "number", "symbol": "word"}

TEMPLATES = {
    # rows joined by "\n"; {X} = query class word; answer = " <code>"
    "T1": "{rows}\nThe selected {noun} is {X}. The corresponding code is",
    "T2": "Codebook:\n{rows}\n\n{Noun}: {X}\nCode:",
    "T3": "{rows}\nQuestion: What is the code for {X}?\nAnswer:",
}


def make_world(domain: str, namespace: str, k: int, n_way: int | None = None):
    rng = random.Random(f"looplens-codebook/{namespace}/{domain}/{k}")
    classes = CLASSES[domain]
    codes = rng.sample(CODES, len(classes))
    mapping = dict(zip(classes, codes))
    order = classes[:]
    rng.shuffle(order)
    return {"world_id": f"{namespace}-{domain}-{k:04d}", "domain": domain, "mapping": mapping, "row_order": order}


def render(world, template: str, query: str):
    d = world["domain"]
    rows = "\n".join(f"{c} = {world['mapping'][c]}" for c in world["row_order"])
    t = TEMPLATES[template]
    prefix = t.split("{X}")[0].format(rows=rows, noun=NOUN[d], Noun=NOUN[d].capitalize())
    suffix = t.split("{X}")[1]
    return prefix, prefix + query + suffix


def query_items(world, template: str, tok):
    """One item per class: source prompt (query c) and its counterfactual (query succ(c))."""
    succ = successor_map(world["domain"])
    items = []
    for c in CLASSES[world["domain"]]:
        prefix, text = render(world, template, c)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        a, b = len(prefix), len(prefix) + len(c)
        span = [i for i, (x, y) in enumerate(offs) if x < b and y > a and y > x]
        items.append({"world_id": world["world_id"], "query": c, "target": succ[c],
                      "code": world["mapping"][c], "target_code": world["mapping"][succ[c]],
                      "text": text, "ids": ids, "qpos": span[-1], "qspan": [span[0], span[-1] + 1],
                      "last": len(ids) - 1})
    return items
