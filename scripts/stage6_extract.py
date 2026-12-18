"""Stage 6b (GPU): states of the WikiText alignment corpus at all 20 sites (16 sampled tokens/passage)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.models.ouro_adapter import OuroAdapter
from looplens.extraction.extract import extract_states
rows = [json.loads(l) for l in open(ROOT / "data/stage6/wikitext_align.jsonl")]
ad = OuroAdapter()
out = ROOT / "cache/stage6"; out.mkdir(parents=True, exist_ok=True)
info = extract_states(ad, None, np.array([r["positions"] for r in rows]), out / "wikitext_states.npy",
                      ids_list=[r["ids"] for r in rows], batch_size=64)
print(info)
