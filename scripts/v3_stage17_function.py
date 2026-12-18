"""Pilot v3 Stage 17 diagnostic (CPU): operator geometry vs function on real states.

For each domain x site group x loop t, on the clean query states of `test` worlds 0-59 (exploration):
  * cosine / norm ratio between predicted deltas of M1_t and M2, M1_t and M1_s (s != t), M1_t and M1full_t;
  * relative Frobenius energy of each M1_t operator captured by the shared M10 bases (V_in V_in^T W U_out U_out^T);
  * effective rank of the state cloud H_t (participation ratio) -- the subspace the operators are actually probed on.
Output: results/pilot_v3/stage17/operator_function_agreement.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.v2.core import GROUPS  # noqa: E402
from looplens.v3.controls import cos, norms  # noqa: E402
from v3_codebook import apply_spec  # noqa: E402


def op(spec):
    W = spec["left"] @ spec["right"]
    return W, spec["my"] - spec["mx"] @ W


def main():
    rows = []
    for d in ("weekday", "month", "symbol"):
        sp = torch.load(ROOT / f"cache/pilot_v3/stage17/specs_{d}.pt", weights_only=False)["specs"]
        z = np.load(ROOT / f"cache/pilot_v2/clean_test_{d}.npz")
        items = pd.read_parquet(ROOT / f"results/pilot_v3/runs/explore_test_{d}_items.parquet")
        n = len(items)
        for g in ("post", "L12"):
            M10 = sp[(g, "M10", 1)]
            for t in (1, 2, 3):
                H = z[GROUPS[g][t - 1]][:n].astype(np.float64)
                Hc = H - H.mean(0)
                ev = np.linalg.svd(Hc, compute_uv=False) ** 2
                pr = ev.sum() ** 2 / (ev ** 2).sum()
                m1 = apply_spec(sp[(g, "M1", t)], H, t)
                r = {"domain": d, "group": g, "loop": t, "state_participation_ratio": pr}
                for name, other in [("M2", sp[(g, "M2", t)]), ("M1full", sp[(g, "M1full", t)])] + \
                        [(f"M1_loop{s}", sp[(g, "M1", s)]) for s in (1, 2, 3) if s != t]:
                    o = apply_spec(other, H, t)
                    r[f"cos_pred_M1_vs_{name}"] = float(np.median(cos(m1, o)))
                    r[f"normratio_pred_{name}_over_M1"] = float(np.median(norms(o) / norms(m1)))
                W, _ = op(sp[(g, "M1", t)])
                P = M10["Vin"] @ M10["Vin"].T @ W @ M10["Uout"] @ M10["Uout"].T
                r["M10_captured_frobenius_energy"] = float((P ** 2).sum() / (W ** 2).sum())
                Ws = [op(sp[(g, "M1", s)])[0] for s in (1, 2, 3)]
                r["frob_cos_M1_t_vs_mean_others"] = float(np.mean([(W * Ws[s - 1]).sum() / np.linalg.norm(W) / np.linalg.norm(Ws[s - 1])
                                                                   for s in (1, 2, 3) if s != t]))
                rows.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/pilot_v3/stage17/operator_function_agreement.csv", index=False)


if __name__ == "__main__":
    main()
