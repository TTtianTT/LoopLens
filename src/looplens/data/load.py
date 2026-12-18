"""Loading Stage-1 rows and extracted states (memmap)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SITES = ["emb"] + [f"it{t}_{s}" for t in (1, 2, 3, 4) for s in ("L06", "L12", "L18", "L24", "post")]
POST = ["it1_post", "it2_post", "it3_post", "it4_post"]


class DomainData:
    def __init__(self, domain: str, root: Path = ROOT):
        self.domain = domain
        self.rows = [json.loads(l) for l in open(root / f"data/stage1/{domain}.jsonl")]
        ids = json.loads((root / f"cache/stage1/{domain}_ids.json").read_text())
        assert ids == [r["sample_id"] for r in self.rows]
        self.states = np.load(root / f"cache/stage1/{domain}_states.npy", mmap_mode="r")
        info = json.loads((root / f"cache/stage1/{domain}_states.done.json").read_text())
        assert info["sites"] == SITES
        self.class_logits = np.load(root / f"cache/stage1/{domain}_states.class_logits.npy")
        self.id2i = {r["sample_id"]: i for i, r in enumerate(self.rows)}

    def idx(self, kind="explicit", split=None):
        return np.array([i for i, r in enumerate(self.rows)
                         if r["kind"] == kind and (split is None or r["split"] == split)], dtype=int)

    def X(self, site: str, idx, pos: int):
        return np.asarray(self.states[SITES.index(site)][idx, pos], dtype=np.float64)

    def labels(self, idx, key="label_idx"):
        return np.array([self.rows[i][key] for i in idx])

    def field(self, idx, key):
        return [self.rows[i][key] for i in idx]

    def pair_index(self, idx):
        """index of the paired (successor-label) sample for each row in idx (explicit only)."""
        return np.array([self.id2i[self.rows[i]["paired_example_id"]] for i in idx])
