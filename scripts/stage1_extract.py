"""Stage 1/2 GPU extraction: states at 20 sites + input embedding, positions [P1, P2], per domain.
Resumable (per-domain .done.json). Usage: stage1_extract.py [domains...]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.models.ouro_adapter import OuroAdapter, environment_record
from looplens.extraction.extract import extract_states
from looplens.data.templates import CLASSES

doms = sys.argv[1:] or ["weekday", "month", "integer", "symbol"]
out = ROOT / "cache/stage1"; out.mkdir(parents=True, exist_ok=True)
ad = OuroAdapter()
log = {"env": environment_record(ad), "runs": {}}
for d in doms:
    rows = [json.loads(l) for l in open(ROOT / f"data/stage1/{d}.jsonl")]
    texts = [r["source_text"] for r in rows]
    pos = np.array([[r["p1"], r["p2"]] for r in rows])
    cls_ids = [ad.tok.encode(" " + c)[0] for c in CLASSES[d]]  # first token of each class word
    info = extract_states(ad, texts, pos, out / f"{d}_states.npy", logit_token_ids=cls_ids)
    (out / f"{d}_ids.json").write_text(json.dumps([r["sample_id"] for r in rows]))
    log["runs"][d] = info
    print(d, info, flush=True)
log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
p = ROOT / "results/pilot_v1/stage1"; p.mkdir(parents=True, exist_ok=True)
(p / f"extract_log_{int(time.time())}.json").write_text(json.dumps(log, indent=1))
