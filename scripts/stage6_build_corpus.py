"""Stage 6a (CPU): task-independent unlabeled alignment corpus from WikiText-103 (raw v1, train split).

* source: HF dataset Salesforce/wikitext, config wikitext-103-raw-v1, local cache snapshot
  (license CC BY-SA 3.0 / GFDL); no download.
* documents = articles delimited by top-level " = Title = " headings
* exclusion: any document containing a capitalised weekday or month name, or any Stage-1/Stage-4
  template fragment (",  according to the notes", "Codebook:", "corresponding code")
* one passage per document: the first paragraph with >= 120 tokens, truncated to 96 tokens
* 16 token positions sampled per passage from positions >= 8 (avoids attention-sink states)
* split by document: 80% align-train / 20% align-val
"""
import glob
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transformers import AutoTokenizer  # noqa: E402

from looplens.data.templates import MONTHS, WEEKDAYS  # noqa: E402
from looplens.models.ouro_adapter import MODEL_ID, MODEL_REVISION  # noqa: E402

N_DOCS = 1500
N_POS = 16
MAXLEN = 96
snap = glob.glob("/dataset1/zailong/cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1")[0]
files = sorted(glob.glob(snap + "/train-*.parquet"))
lines = pd.concat([pd.read_parquet(f) for f in files]).text.tolist()
docs, cur, title = [], [], None
for ln in lines:
    if re.match(r"^ = [^=].* = \n$", ln):
        if cur:
            docs.append((title, cur))
        title, cur = ln.strip(" =\n"), []
    elif ln.strip() and not ln.startswith(" = = "):
        cur.append(ln.strip())
if cur:
    docs.append((title, cur))
bad = re.compile(r"\b(" + "|".join(WEEKDAYS + MONTHS) + r")\b")
frag = ["according to the notes", "Codebook:", "corresponding code"]
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
rng = random.Random(20261218)
order = list(range(len(docs)))
rng.shuffle(order)
out, n_excl = [], 0
for di in order:
    title, paras = docs[di]
    full = " ".join(paras)
    if bad.search(full) or any(f in full for f in frag):
        n_excl += 1
        continue
    para = next((p for p in paras if len(tok.encode(p)) >= 120), None)
    if para is None:
        continue
    ids = tok.encode(para)[:MAXLEN]
    pos = sorted(rng.sample(range(8, len(ids)), N_POS))
    out.append({"doc_id": f"wt103-{di}", "title": title, "ids": ids, "positions": pos})
    if len(out) == N_DOCS:
        break
for k, r in enumerate(out):
    r["split"] = "align_train" if k < int(0.8 * N_DOCS) else "align_val"
p = ROOT / "data/stage6"
p.mkdir(parents=True, exist_ok=True)
(p / "wikitext_align.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
man = {"source": "Salesforce/wikitext wikitext-103-raw-v1 train (local cache)", "snapshot": snap,
       "license": "CC BY-SA 3.0 / GFDL", "n_docs_scanned_until_full": len(out) + n_excl,
       "n_excluded_weekday_month_or_template": n_excl, "n_docs": len(out), "tokens_per_doc": N_POS,
       "n_pairs_train": sum(r["split"] == "align_train" for r in out) * N_POS,
       "n_pairs_val": sum(r["split"] == "align_val" for r in out) * N_POS,
       "sha256": hashlib.sha256((p / "wikitext_align.jsonl").read_bytes()).hexdigest()}
(ROOT / "manifests/stage6_corpus_manifest.json").write_text(json.dumps(man, indent=1))
print(man)
