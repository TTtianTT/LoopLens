"""Pilot v3 Stage 16: pre-registered selection of the single primary unlabeled scalar on validation worlds
(edtrain 192-239). Candidates {S1..S5} U {S1k..S5k}; criterion = mean success over the 18 cells
(primary pairs L1>L3, L1>L2, L2>L3 x 3 domains x 2 sites), each cell = mean over its runs.
Ties (within 0.5 pp of the best) -> fewer information sources (no kappa before kappa) -> lower S-number."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/pilot_v3/runs"
CANDS = ["S1_wiki_rms", "S2_wiki_crms", "S3_example_norm", "S4_example_cnorm", "S5_wiki_median",
         "S1k_wiki_rms", "S2k_wiki_crms", "S3k_example_norm", "S4k_example_cnorm", "S5k_wiki_median"]
PRIMARY = [(1, 3), (1, 2), (2, 3)]
frames = []
for d in ("weekday", "month", "symbol"):
    r = pd.read_parquet(R / f"val_edtrain_{d}_runs.parquet").merge(pd.read_parquet(R / f"val_edtrain_{d}_blocks.parquet"), on="block")
    r["domain"] = d
    frames.append(r)
r = pd.concat(frames)
r = r[r.cond.isin(CANDS + ["S0_unit", "S5t_task_median", "S6_editor_ratio", "S7_valscalar", "S8_oracle_norm"])]
r = r[[(a, b) in PRIMARY for a, b in zip(r.src, r.tgt)]]
cell = r.groupby(["cond", "domain", "group", "src", "tgt"]).success.mean()
assert cell.groupby("cond").size().eq(18).all()
score = cell.groupby("cond").mean().sort_values(ascending=False)
best = score[CANDS].max()
tied = [c for c in CANDS if score[c] >= best - 0.005]
order = sorted(tied, key=lambda c: ("k_" in c, int(c[1])))
choice = order[0]
out = {"criterion": __doc__, "scores": score.round(5).to_dict(), "best_value": best, "tied_within_0.5pp": tied,
       "primary_unlabeled_scalar": choice}
(ROOT / "results/pilot_v3/stage16/primary_selection.json").write_text(json.dumps(out, indent=1))
print(score.round(4).to_string())
print("tied", tied, "->", choice)
