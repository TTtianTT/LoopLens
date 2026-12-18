"""Stage 4b (GPU): states of the chosen codebook template on EDITOR-TRAIN worlds (namespace
'edtrain', disjoint from calibration and test), all 20 sites + input embedding, at the query
token and the final token. Used to fit in-format editors and readers (CPU, stage4_fit.py)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.codebook import make_world, query_items  # noqa: E402
from looplens.extraction.extract import extract_states  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter  # noqa: E402

N_WORLDS = 240
DOMAINS = sys.argv[1:] or ["weekday", "month", "symbol", "integer"]
T = json.loads((ROOT / "results/pilot_v1/stage4/calibration_decision.json").read_text())["chosen_template"]
out = ROOT / "cache/stage4"
out.mkdir(parents=True, exist_ok=True)
ad = OuroAdapter()
for d in DOMAINS:
    items = []
    for k in range(N_WORLDS):
        items += query_items(make_world(d, "edtrain", k), T, ad.tok)
    meta = [{kk: v for kk, v in it.items() if kk != "ids"} for it in items]
    (out / f"edtrain_{d}_items.json").write_text(json.dumps({"template": T, "items": meta}))
    pos = np.array([[it["qpos"], it["last"]] for it in items])
    info = extract_states(ad, [it["text"] for it in items], pos, out / f"edtrain_{d}_states.npy",
                          expected_ids=[it["ids"] for it in items])
    print(d, len(items), info["sec"], flush=True)
