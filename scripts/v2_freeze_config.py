"""Pilot v2: select C12 scalars on validation worlds (edtrain 192-239) and freeze the Stage 8 configuration
(configs/pilot_v2_stage8.json) BEFORE any confirmation-world run. Rule (pre-specified): per (domain, site group,
source loop, target loop, kind) the alpha with the highest mean causal success; ties within 0.5 pp -> alpha
closest to 1 on a log scale."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S8 = ROOT / "results/pilot_v2/stage8"
cfg = {"template": "T2", "editor_rank": "N-1 (v1 Stage-4 editors, lambda chosen on validation worlds)",
       "sites": {"post": ["it1_post", "it2_post", "it3_post"], "L12": ["it1_L12", "it2_L12", "it3_L12"]},
       "pairs": "all ordered pairs among loops 1-3 (+ same-loop references)",
       "conditions": ["C0_identity", "C1_native", "C2_direct", "C2ctr_direct_tgtcenter", "C2std_direct_tgtstd",
                      "C3_pred_transplant", "C4_oracle_src_delta", "C5_target_patch", "C6_nm_pred_transplant",
                      "C7_nm_oracle_src", "C8_random_nm", "C9_wrong_world", "C10_wrong_class", "C11_class_mean",
                      "C12p_scalar_pred", "C12o_scalar_orc"],
       "metrics": ["success", "eligible", "local_decode_target", "target_prob", "margin", "delta_norm", "cos_native",
                   "cos_oracle", "rel_l2_to_target", "retain_source", "unrelated"],
       "random_seeds": {"conditions_post": 20261218, "conditions_L12": 20261219},
       "alpha_grid": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0], "alpha": {}, "alpha_val_success": {}}
rows = []
for f in sorted(S8.glob("runs_val_edtrain_*.parquet")):
    df = pd.read_parquet(f)
    d, g = df.domain.iloc[0], df.group.iloc[0]
    m = df.groupby(["cond", "src_loop", "tgt_loop", "alpha"], observed=True).success.mean().reset_index()
    for (c, i, j), x in m.groupby(["cond", "src_loop", "tgt_loop"], observed=True):
        best = x.success.max()
        cand = x[x.success >= best - 0.005].copy()
        cand["dist"] = np.abs(np.log(cand.alpha))
        a = float(cand.sort_values("dist").alpha.iloc[0])
        key = f"{d}|{g}|{int(i)}|{int(j)}|{c}"
        cfg["alpha"][key] = a
        cfg["alpha_val_success"][key] = {"chosen": float(x[x.alpha == a].success.iloc[0]),
                                         "alpha1": float(x[x.alpha == 1.0].success.iloc[0])}
        rows.append(dict(domain=d, group=g, cond=c, src_loop=int(i), tgt_loop=int(j), alpha=a,
                         val_success=cfg["alpha_val_success"][key]["chosen"], val_success_alpha1=cfg["alpha_val_success"][key]["alpha1"]))
need = {f"{d}|{g}" for d in sys.argv[1:] for g in ("post", "L12")}
have = {k.rsplit("|", 3)[0] for k in cfg["alpha"]}
assert need <= have, need - have
blob = json.dumps(cfg, sort_keys=True)
cfg["sha256_of_content"] = hashlib.sha256(blob.encode()).hexdigest()
(ROOT / "configs/pilot_v2_stage8.json").write_text(json.dumps(cfg, indent=1))
pd.DataFrame(rows).to_csv(S8 / "scalar_selection_validation.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index=["domain", "group", "cond", "src_loop"], columns="tgt_loop", values="alpha").to_string())
