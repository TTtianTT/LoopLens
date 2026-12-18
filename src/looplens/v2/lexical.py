"""Pilot v2 Stage 9 tasks that avoid reading the answer's lexical identity at the edit position.

Task A (neutral suffix, explicit):  "Codebook:\n{rows}\n\nThe selected day is {X}. Its code is" -> code(X)
    tokens after X ('.', ' Its', ' code', ' is') are identical for every class.
Task B (implicit lookup): "Codebook:\n{rows}\n\n<phrasing with {X} and an operation>" -> code(op(X)),
    op in {+1, -1, +2}; the answer class op(X) never appears in the query; every code appears once
    in the table; different (X, op) give the same answer class.
Counterfactual partner: same world, same op/phrasing, X' = succ(X)  (answer becomes op(succ X)).
"""
from __future__ import annotations

from ..data.codebook import make_world
from ..data.templates import CLASSES

HEAD = {"weekday": "Codebook:\n{rows}\n\n", "month": "Codebook:\n{rows}\n\n"}
TASK_A = {"weekday": "The selected day is {X}. Its code is", "month": "The selected month is {X}. Its code is"}
OPS = {
    "weekday": {"+1": "tomorrow", "-1": "yesterday", "+2": "the day after tomorrow"},
    "month": {"+1": "next month", "-1": "last month", "+2": "the month after next"},
}
PHRASINGS = {
    "weekday": ["Today is {X}. The code for {op} is", "If today is {X}, then the code for {op} is",
                "Suppose it is {X} today. The code of {op} is"],
    "month": ["This month is {X}. The code for {op} is", "If this month is {X}, then the code for {op} is",
              "Suppose it is {X} now. The code of {op} is"],
}
SHIFT = {"+1": 1, "-1": -1, "+2": 2}


def _succ(d, c, k=1):
    cl = CLASSES[d]
    return cl[(cl.index(c) + k) % len(cl)]


def render_item(tok, w, task, X, op=None, ph=0):
    d = w["domain"]
    rows = "\n".join(f"{c} = {w['mapping'][c]}" for c in w["row_order"])
    tmpl = TASK_A[d] if task == "A" else PHRASINGS[d][ph].replace("{op}", OPS[d][op])
    pre, post = tmpl.split("{X}")
    prefix = HEAD[d].format(rows=rows) + pre
    text = prefix + X + post
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    a, b = len(prefix), len(prefix) + len(X)
    span = [i for i, (x, y) in enumerate(offs) if x < b and y > a and y > x]
    ans = X if task == "A" else _succ(d, X, SHIFT[op])
    return {"world_id": w["world_id"], "query": X, "answer_class": ans, "op": op or "id", "ph": ph,
            "code": w["mapping"][ans], "text": text, "ids": ids, "qpos": span[-1], "nq": len(span),
            "last": len(ids) - 1, "table": sorted(w["mapping"].values())}


def build_items(tok, d, task, namespace, ks, combos_per_item=None):
    """combos_per_item: for task B, None = all 9 (op, phrasing) combos; an int m = m combos per
    world, rotating deterministically with the world index k (all classes of a world share the combos,
    so every item keeps its counterfactual partner)."""
    combos = [("+1", 0)] if task == "A" else [(op, ph) for op in ("+1", "-1", "+2") for ph in range(3)]
    items = []
    for k in ks:
        w = make_world(d, namespace, k)
        for ci, X in enumerate(CLASSES[d]):
            cs = combos if (task == "A" or combos_per_item is None) else \
                [combos[(k + 3 * r) % len(combos)] for r in range(combos_per_item)]
            for op, ph in cs:
                it = render_item(tok, w, task, X, op if task == "B" else None, ph)
                it["k"] = int(k)
                it["combo"] = f"{op}|{ph}"
                items.append(it)
    key = {(it["world_id"], it["combo"], it["query"]): i for i, it in enumerate(items)}
    for i, it in enumerate(items):
        j = key.get((it["world_id"], it["combo"], _succ(d, it["query"])))
        it["partner"] = j
        it["target_code"] = items[j]["code"] if j is not None else None
        it["target"] = items[j]["answer_class"] if j is not None else None
        it["valid_pair"] = (j is not None and it["nq"] == 1 and items[j]["nq"] == 1 and it["qpos"] == items[j]["qpos"]
                            and len(it["ids"]) == len(items[j]["ids"])
                            and it["ids"][:it["qpos"]] == items[j]["ids"][:it["qpos"]]
                            and it["ids"][it["qpos"] + 1:] == items[j]["ids"][it["qpos"] + 1:])
    return items


def build_items_degraded(tok, d, namespace, ks, n_way, ops=("+1", "+2"), phrasings=(0, 1, 2), per_world=None):
    """Task B with a reduced codebook (degradation logged by the caller). For each (world, X, op, phrasing):
    table = {op(X), op(succ X)} + (n_way - 2) other random classes (never X), rows in the world's order.
    The source prompt and its counterfactual (X -> succ X) share that table and are emitted as a pair:
    even index = source item, odd index = counterfactual prompt (partner). per_world: number of (op, phrasing)
    combos per world (rotating with k), None = all."""
    import random as _r
    combos = [(op, ph) for op in ops for ph in phrasings]
    items = []
    for k in ks:
        w = make_world(d, namespace, k)
        rng = _r.Random(f"looplens-v2-degraded/{namespace}/{d}/{k}/{n_way}")
        cs = combos if per_world is None else [combos[(k + r) % len(combos)] for r in range(per_world)]
        for X in CLASSES[d]:
            for op, ph in cs:
                a, b = _succ(d, X, SHIFT[op]), _succ(d, _succ(d, X), SHIFT[op])
                others = [c for c in CLASSES[d] if c not in (X, a, b)]
                keep = {a, b} | set(rng.sample(others, n_way - 2))
                w2 = dict(w, row_order=[c for c in w["row_order"] if c in keep])
                src = render_item(tok, w2, "B", X, op, ph)
                cf = render_item(tok, w2, "B", _succ(d, X), op, ph)
                for it in (src, cf):
                    it["table"] = sorted(w["mapping"][c] for c in keep)
                    it["k"] = int(k)
                    it["combo"] = f"{op}|{ph}"
                    it["x_in_table"] = it["query"] in keep
                n0 = len(items)
                src.update(partner=n0 + 1, target_code=cf["code"], target=cf["answer_class"], role="src")
                cf.update(partner=n0 + 1, target_code=cf["code"], target=cf["answer_class"], role="cf")
                ok = (src["nq"] == 1 and cf["nq"] == 1 and src["qpos"] == cf["qpos"] and len(src["ids"]) == len(cf["ids"])
                      and src["ids"][:src["qpos"]] == cf["ids"][:cf["qpos"]] and src["ids"][src["qpos"] + 1:] == cf["ids"][cf["qpos"] + 1:])
                src["valid_pair"] = ok
                cf["valid_pair"] = False
                items += [src, cf]
    return items


# Task C (fallback, no codebook): implicit successor-style computation answered with a class word.
OPS_C = {
    "weekday": {"+1": ("Tomorrow", "tomorrow"), "-1": ("Yesterday", "yesterday"), "+2": ("The day after tomorrow", "the day after tomorrow")},
    "month": {"+1": ("Next month", "next month"), "-1": ("Last month", "last month"), "+2": ("The month after next", "the month after next")},
}
PHRASINGS_C = {
    "weekday": ["Today is {X}. {Op} is", "If today is {X}, then {op} is", "It is {X} today, which means that {op} is"],
    "month": ["This month is {X}. {Op} is", "If this month is {X}, then {op} is", "It is {X} now, which means that {op} is"],
}


def build_items_C(tok, d, namespace, ks, per_world=None):
    """Answer = op(X) as a class word (argmax over the class words); counterfactual X -> succ X.
    'table' holds the class words (scored with vocab = CLASSES[d]). per_world rotates (op, phrasing) with k."""
    import random as _r
    from ..data.templates import CITIES, NAMES
    combos = [(op, ph) for op in ("+1", "-1", "+2") for ph in range(3)]
    items = []
    for k in ks:
        rng = _r.Random(f"looplens-v2-taskC/{namespace}/{d}/{k}")
        lead = f"{rng.choice(NAMES)} is staying in {rng.choice(CITIES)}. "
        cs = combos if per_world is None else [combos[(k + 3 * r) % len(combos)] for r in range(per_world)]
        for X in CLASSES[d]:
            for op, ph in cs:
                Op, op_l = OPS_C[d][op]
                pre, post = PHRASINGS_C[d][ph].replace("{Op}", Op).replace("{op}", op_l).split("{X}")
                pre = lead + pre
                text = pre + X + post
                enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                a, b = len(pre), len(pre) + len(X)
                span = [i for i, (x, y) in enumerate(offs) if x < b and y > a and y > x]
                ans = _succ(d, X, SHIFT[op])
                items.append({"world_id": f"{namespace}-{d}-{k:04d}", "k": int(k), "query": X, "answer_class": ans, "op": op,
                              "ph": ph, "combo": f"{op}|{ph}", "code": ans, "text": text, "ids": ids, "qpos": span[-1],
                              "nq": len(span), "last": len(ids) - 1, "table": list(CLASSES[d])})
    key = {(it["world_id"], it["combo"], it["query"]): i for i, it in enumerate(items)}
    for i, it in enumerate(items):
        j = key[(it["world_id"], it["combo"], _succ(d, it["query"]))]
        it.update(partner=j, target_code=items[j]["code"], target=items[j]["answer_class"])
        it["valid_pair"] = (it["nq"] == 1 and items[j]["nq"] == 1 and it["qpos"] == items[j]["qpos"] and len(it["ids"]) == len(items[j]["ids"])
                            and it["ids"][:it["qpos"]] == items[j]["ids"][:it["qpos"]] and it["ids"][it["qpos"] + 1:] == items[j]["ids"][it["qpos"] + 1:])
    return items
