"""Stage-1 dataset construction (CPU only).

Design
* A *scene* = (template family, lead-in, fillers). Each scene is rendered once per class,
  so the minimal pair for class c is (scene, c) -> (scene, succ(c)) and the target text of
  one sample is the source text of its paired sample (``paired_example_id``).
* Split is by template family (no family crosses train/val/test). Lead-ins and filler names
  are generic and shared across splits; they never contain class words.
* P1 = last token of the class word; P2 = last token of FIXED_SUFFIX (identical ids for all
  samples, asserted). Implicit samples: P1 = mentioned word, P_last = final prompt token.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .templates import (CITIES, CLASSES, EXPLICIT, FIXED_SUFFIX, IMPLICIT, NAMES, successor_map,
                        symbol_cycle)

LEADINS = ["", "As {name2} mentioned, ", "Last time I checked, ", "{name2} reminded everyone that ",
           "Apparently, ", "It turns out that ", "Just to confirm, ", "{name2} told me that ",
           "For the record, ", "People in {city2} know that "]

# families per split and scenes per family per split
SPLIT_FAMILIES = {"train": 18, "val": 6, "test": 8}
SCENES = {  # (train, val, test) scenes per family
    "weekday": (10, 8, 12), "month": (6, 5, 7), "integer": (4, 3, 5), "symbol": (6, 5, 7),
}
IMPLICIT_SPLIT = {"train": 7, "val": 2, "test": 3}
IMPLICIT_SCENES = {"weekday": 5, "month": 4}


def _lc_first(s: str) -> str:
    if s.startswith("{"):
        return s
    return s[0].lower() + s[1:]


def render_prefix(template: str, leadin: str, fill: dict) -> str:
    body = template if not leadin else _lc_first(template)
    pre = (leadin + body).split("{X}")[0]
    return pre.format(**fill)


def token_spans(tok, text: str, x_start: int, x_end: int):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    span = [i for i, (a, b) in enumerate(offs) if a < x_end and b > x_start and b > a]
    assert span, (text, x_start, x_end)
    assert span == list(range(span[0], span[-1] + 1))
    return ids, span


def build_domain(tok, domain: str, seed: int):
    rng = random.Random(f"looplens-stage1/{domain}/{seed}")
    fams = list(range(len(EXPLICIT[domain])))
    rng.shuffle(fams)
    split_of = {}
    k = 0
    for sp, n in SPLIT_FAMILIES.items():
        for f in fams[k:k + n]:
            split_of[f] = sp
        k += n
    assert k == len(fams), (domain, len(fams))
    succ = successor_map(domain)
    classes = CLASSES[domain]
    nsc = dict(zip(["train", "val", "test"], SCENES[domain]))
    rows = []
    suffix_ids_ref = None
    for f in sorted(split_of):
        sp = split_of[f]
        tmpl = EXPLICIT[domain][f]
        seen = set()
        sc = 0
        while sc < nsc[sp]:
            name, name2 = rng.sample(NAMES, 2)
            city, city2 = rng.sample(CITIES, 2)
            leadin = rng.choice(LEADINS)
            fill = {"name": name, "city": city, "name2": name2, "city2": city2}
            prefix = render_prefix(tmpl, leadin, fill)
            if prefix in seen:
                continue
            seen.add(prefix)
            scene_id = f"{domain}-f{f:02d}-s{sc:03d}"
            texts = {}
            for c in classes:
                text = prefix + c + FIXED_SUFFIX
                ids, span = token_spans(tok, text, len(prefix), len(prefix) + len(c))
                suf = ids[-len(tok.encode(FIXED_SUFFIX)):]
                if suffix_ids_ref is None:
                    suffix_ids_ref = suf
                assert suf == suffix_ids_ref, (text, suf)
                texts[c] = (text, ids, span)
            # prefix tokens before the class word must be identical across classes
            pre_lens = {tuple(texts[c][1][: texts[c][2][0]]) for c in classes}
            ok_prefix = len(pre_lens) == 1
            for c in classes:
                text, ids, span = texts[c]
                t_text, t_ids, t_span = texts[succ[c]]
                rows.append({
                    "sample_id": f"{scene_id}-{c}", "domain": domain, "kind": "explicit",
                    "template_family": f"{domain}-f{f:02d}", "template": tmpl, "leadin": leadin,
                    "scene_id": scene_id, "label": c, "label_idx": classes.index(c),
                    "target_label": succ[c], "source_text": text, "target_text": t_text,
                    "source_token_span": [span[0], span[-1] + 1], "target_token_span": [t_span[0], t_span[-1] + 1],
                    "p1": span[-1], "fixed_suffix_position": len(ids) - 1, "p2": len(ids) - 1,
                    "n_tokens": len(ids), "target_p1": t_span[-1], "target_p2": len(t_ids) - 1,
                    "paired_example_id": f"{scene_id}-{succ[c]}", "split": sp, "random_seed": seed,
                    "prefix_tokens_identical_across_classes": ok_prefix,
                })
            sc += 1
    return rows, split_of


def build_implicit(tok, domain: str, seed: int):
    rng = random.Random(f"looplens-stage1-implicit/{domain}/{seed}")
    fams = list(range(len(IMPLICIT[domain])))
    rng.shuffle(fams)
    split_of, k = {}, 0
    for sp, n in IMPLICIT_SPLIT.items():
        for f in fams[k:k + n]:
            split_of[f] = sp
        k += n
    assert k == len(fams)
    succ = successor_map(domain)
    classes = CLASSES[domain]
    rows = []
    leadins = ["", "Apparently, ", "Just to confirm, ", "For the record, ", "{name2} told me that "]
    for f in sorted(split_of):
        sp = split_of[f]
        tmpl = IMPLICIT[domain][f]
        seen = set()
        sc = 0
        while sc < IMPLICIT_SCENES[domain]:
            name, name2 = rng.sample(NAMES, 2)
            leadin = rng.choice(leadins)
            fill = {"name": name, "name2": name2}
            prefix = render_prefix(tmpl, leadin, fill)
            rest = tmpl.split("{X}")[1].format(**fill)
            key = (prefix, rest)
            if key in seen:
                if len(seen) >= 3 * IMPLICIT_SCENES[domain]:
                    break
                continue
            seen.add(key)
            scene_id = f"{domain}-imp-f{f:02d}-s{sc:03d}"
            for c in classes:
                text = prefix + c + rest
                ids, span = token_spans(tok, text, len(prefix), len(prefix) + len(c))
                rows.append({
                    "sample_id": f"{scene_id}-{c}", "domain": domain, "kind": "implicit",
                    "template_family": f"{domain}-imp-f{f:02d}", "template": tmpl, "leadin": leadin,
                    "scene_id": scene_id, "input_label": c, "label": succ[c],
                    "label_idx": classes.index(succ[c]), "input_label_idx": classes.index(c),
                    "source_text": text, "source_token_span": [span[0], span[-1] + 1], "p1": span[-1],
                    "p2": len(ids) - 1, "n_tokens": len(ids), "split": sp, "random_seed": seed,
                })
            sc += 1
    return rows, split_of


def tokenization_report(tok):
    rep = {}
    for d, cl in CLASSES.items():
        rep[d] = {}
        for c in cl:
            ids = tok.encode(" " + c)
            rep[d][c] = {"with_leading_space": [tok.decode([t]) for t in ids], "n_tokens": len(ids),
                         "ids": ids, "no_space_n_tokens": len(tok.encode(c))}
    return rep


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def build_all(tok, out_dir: Path, manifest_path: Path, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    man = {"seed": seed, "fixed_suffix": FIXED_SUFFIX, "fixed_suffix_tokens": [tok.decode([t]) for t in tok.encode(FIXED_SUFFIX)],
           "symbol_cycle_order": symbol_cycle()[1], "tokenization": tokenization_report(tok),
           "domains": {}, "leadins": LEADINS}
    for d in ["weekday", "month", "integer", "symbol"]:
        rows, split_of = build_domain(tok, d, seed)
        if d in IMPLICIT:
            irows, isplit = build_implicit(tok, d, seed)
        else:
            irows, isplit = [], {}
        allrows = rows + irows
        p = out_dir / f"{d}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in allrows))
        info = {"file": str(p.relative_to(out_dir.parent.parent)),
                "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "n_explicit": len(rows), "n_implicit": len(irows),
                "family_split": {f"{d}-f{f:02d}": s for f, s in sorted(split_of.items())},
                "implicit_family_split": {f"{d}-imp-f{f:02d}": s for f, s in sorted(isplit.items())},
                "splits": {}}
        for kind, rr in [("explicit", rows), ("implicit", irows)]:
            for sp in ["train", "val", "test"]:
                sel = [r for r in rr if r["split"] == sp]
                if not sel:
                    continue
                info["splits"][f"{kind}/{sp}"] = {
                    "n": len(sel), "n_families": len({r['template_family'] for r in sel}),
                    "n_scenes": len({r['scene_id'] for r in sel}),
                    "class_counts": dict(Counter(r["label"] for r in sel)),
                    "ids_sha256": sha(sorted(r["sample_id"] for r in sel)),
                    "n_unique_texts": len({r["source_text"] for r in sel}),
                }
        info["prefix_identical_fraction"] = sum(r.get("prefix_tokens_identical_across_classes", True) for r in rows) / len(rows)
        man["domains"][d] = info
    man["manifest_sha256"] = sha(man["domains"])
    manifest_path.write_text(json.dumps(man, indent=1))
    return man
