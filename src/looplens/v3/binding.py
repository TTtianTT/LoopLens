"""Pilot v3 Stage 18: context-dependent entity binding worlds.

A world binds N entities (single-token names) to the N attributes of a fixed set (each attribute used once).
The query names one entity Q; the answer is Q's attribute. The counterfactual prompt moves Q's attribute a to
succ(a) (cyclic order of the attribute list) by swapping a with the entity that holds succ(a): the token multiset,
length and every position are identical, the query entity token and suffix are identical, and only the two
binding attribute tokens differ. The 'wrong' prompt (N >= 3) gives Q the attribute succ(succ(a)) the same way.
"""
from __future__ import annotations

import random

NAMES = ["Alice", "Bob", "Tom", "Ben", "Sam", "Max", "Anna", "Jack", "Mary", "John", "Paul", "Mark", "Sarah",
         "David", "James", "Peter", "Chris", "Frank"]
ATTRS = {"B1": ["red", "blue", "green", "yellow"], "B2": ["cat", "dog", "bird", "fish"]}
TEMPLATES = {"B1": ("{E} carries the {a} key.", "The selected person is {Q}.\nThe colour of their key is"),
             "B2": ("{E} owns a {a}.", "The selected person is {Q}.\nTheir pet is a")}


def make_world(template, n, namespace, k):
    rng = random.Random(f"looplens-binding/{namespace}/{template}/{n}/{k}")
    ents = rng.sample(NAMES, n)
    attrs = ATTRS[template][:n]
    perm = rng.sample(attrs, n)
    return {"world_id": f"{namespace}-{template}-n{n}-{k:04d}", "template": template, "n": n, "entities": ents,
            "assign": dict(zip(ents, perm)), "attrs": attrs}


def render(world, assign, q):
    sent, query = TEMPLATES[world["template"]]
    body = " ".join(sent.format(E=e, a=assign[e]) for e in world["entities"])
    return body + "\n" + query.format(Q=q)


def moved(world, q, steps):
    """Assignment in which q holds the attribute `steps` after its own (swap with the current holder)."""
    at = world["attrs"]
    a = world["assign"][q]
    b = at[(at.index(a) + steps) % len(at)]
    holder = next(e for e, x in world["assign"].items() if x == b)
    new = dict(world["assign"])
    new[q], new[holder] = b, a
    return new, b


def world_items(world, tok):
    """One item per entity: source / counterfactual (/ wrong) token ids and positions."""
    out = []
    for q in world["entities"]:
        src = render(world, world["assign"], q)
        cf_assign, tgt = moved(world, q, 1)
        cf = render(world, cf_assign, q)
        ids_s, ids_c = tok.encode(src), tok.encode(cf)
        assert len(ids_s) == len(ids_c)
        diff = [i for i, (a, b) in enumerate(zip(ids_s, ids_c)) if a != b]
        assert len(diff) == 2, diff
        body_len = len(tok.encode(render(world, world["assign"], q).split("\n")[0]))
        assert body_len % world["n"] == 0
        sl = body_len // world["n"]
        qi = world["entities"].index(q)
        q_attr = next(p for p in diff if p // sl == qi)
        h_attr = next(p for p in diff if p != q_attr)
        it = {"world_id": world["world_id"], "q": q, "answer": world["assign"][q], "target": tgt, "ids": ids_s,
              "entities": world["entities"], "sent_len": sl, "q_attr": q_attr, "h_attr": h_attr,
              "ids_cf": ids_c, "diff_pos": diff, "last": len(ids_s) - 1, "attrs": world["attrs"]}
        # query entity position: last occurrence of the Q token
        qid = tok.encode(" " + q)
        assert len(qid) == 1
        it["qpos"] = max(i for i, x in enumerate(ids_s) if x == qid[0])
        if world["n"] >= 3:
            w_assign, wa = moved(world, q, 2)
            it["ids_wrong"] = tok.encode(render(world, w_assign, q))
            it["wrong"] = wa
        out.append(it)
    return out


def attr_token_ids(tok, template):
    ids = [tok.encode(" " + a) for a in ATTRS[template]]
    assert all(len(x) == 1 for x in ids)
    return [x[0] for x in ids]


POS_KINDS = ("q_attr", "h_attr", "q_attr_next", "h_attr_next", "qpos", "final")
LEXICAL = {"q_attr": True, "h_attr": True, "q_attr_next": False, "h_attr_next": False, "qpos": False, "final": False}


def pos_of(it, kind):
    return {"q_attr": it["q_attr"], "h_attr": it["h_attr"], "q_attr_next": it["q_attr"] + 1,
            "h_attr_next": it["h_attr"] + 1, "qpos": it["qpos"], "final": it["last"]}[kind]
