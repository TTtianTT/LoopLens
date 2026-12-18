"""Stage 5: representation geometry across loops (CPU), on Stage-1 explicit data.

Three spaces (subspaces fitted on TRAIN rows, validated on TEST rows):
  A  full state space (all samples)        -> top-k PCA basis (k = 32)
  B  semantic class-centroid subspace       -> centred class centroids, k = N-1
  C  edit subspace (minimal-pair deltas)    -> top-(N-1) PCA of h_target - h_source
Pairwise (site i, site j) metrics on the same inputs/positions; per-site spectra.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import DomainData  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.geometry.metrics import (basis, captured_variance, class_centroids, cos_rows, effective_rank,  # noqa: E402
                                       linear_cka, participation_ratio, principal_angles, procrustes_residual,
                                       spectrum)

OUT = ROOT / "results/pilot_v1/stage5"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {"post": ["it1_post", "it2_post", "it3_post", "it4_post"],
          "L12": ["it1_L12", "it2_L12", "it3_L12", "it4_L12"],
          "L24pre": ["it1_L24", "it2_L24", "it3_L24", "it4_L24"]}
DOMAINS = ["weekday", "month", "integer", "symbol"]
K_FULL = 32


def main():
    rows, spec_rows = [], []
    for d in DOMAINS:
        dd = DomainData(d)
        C = len(CLASSES[d])
        tr, te = dd.idx("explicit", "train"), dd.idx("explicit", "test")
        ytr, yte = dd.labels(tr), dd.labels(te)
        trp, tep = dd.pair_index(tr), dd.pair_index(te)
        for pos, ptag in [(0, "P1"), (1, "P2")]:
            for g, sites in GROUPS.items():
                X = {s: dd.X(s, tr, pos) for s in sites}
                Xt = {s: dd.X(s, te, pos) for s in sites}
                Dtr = {s: dd.X(s, trp, pos) - X[s] for s in sites}
                Dte = {s: dd.X(s, tep, pos) - Xt[s] for s in sites}
                bases = {}
                for s in sites:
                    lam = spectrum(X[s])
                    mu_c = class_centroids(X[s], ytr, C)
                    mu_te = class_centroids(Xt[s], yte, C)
                    QA = basis(X[s] - X[s].mean(0), K_FULL)
                    QB = basis(mu_c - mu_c.mean(0), C - 1)
                    QC = basis(Dtr[s] - Dtr[s].mean(0), C - 1)
                    bases[s] = (QA, QB, QC)
                    nrm = np.linalg.norm(Xt[s], axis=1)
                    spec_rows.append(dict(domain=d, position=ptag, group=g, site=s, eff_rank=effective_rank(lam),
                                          participation_ratio=participation_ratio(lam),
                                          norm_mean=float(nrm.mean()), norm_sd=float(nrm.std()),
                                          norm_p05=float(np.percentile(nrm, 5)), norm_p95=float(np.percentile(nrm, 95)),
                                          delta_norm_mean=float(np.linalg.norm(Dte[s], axis=1).mean()),
                                          semantic_var_frac=float(((mu_c - mu_c.mean(0)) ** 2).sum(1).mean() /
                                                                  ((X[s] - X[s].mean(0)) ** 2).sum(1).mean()),
                                          spectrum_top64=json.dumps((lam[:64] / lam.sum()).round(6).tolist()),
                                          # held-out validation of own subspaces
                                          B_test_centroid_var_captured=captured_variance(QB, mu_te - mu_te.mean(0)),
                                          C_test_delta_var_captured=captured_variance(QC, Dte[s] - Dte[s].mean(0))))
                for si in sites:
                    for sj in sites:
                        if si == sj:
                            continue
                        mi, mj = X[si].mean(0), X[sj].mean(0)
                        ang = {sp: principal_angles(bases[si][k], bases[sj][k]) for k, sp in enumerate("ABC")}
                        mu_te_j = class_centroids(Xt[sj], yte, C)
                        rec = dict(domain=d, position=ptag, group=g, site_i=si, site_j=sj,
                                   loop_i=int(si[2]), loop_j=int(sj[2]),
                                   mean_shift_rel=float(np.linalg.norm(mi - mj) / np.linalg.norm(X[sj], axis=1).mean()),
                                   mean_cos=float(mi @ mj / (np.linalg.norm(mi) * np.linalg.norm(mj))),
                                   pair_cos=float(cos_rows(Xt[si], Xt[sj]).mean()),
                                   centered_pair_cos=float(cos_rows(Xt[si] - mi, Xt[sj] - mj).mean()),
                                   cka=linear_cka(Xt[si], Xt[sj]),
                                   delta_pair_cos=float(cos_rows(Dte[si], Dte[sj]).mean()),
                                   procrustes_resid_full=procrustes_residual(X[si], X[sj], Xt[si], Xt[sj])[0],
                                   procrustes_resid_delta=procrustes_residual(Dtr[si], Dtr[sj], Dte[si], Dte[sj])[0],
                                   # cross-site subspace validation on TEST: does site-i's subspace capture site-j's test variance?
                                   B_cross_captured=captured_variance(bases[si][1], mu_te_j - mu_te_j.mean(0)),
                                   C_cross_captured=captured_variance(bases[si][2], Dte[sj] - Dte[sj].mean(0)))
                        for sp in "ABC":
                            rec[f"{sp}_angle_mean"] = float(ang[sp].mean())
                            rec[f"{sp}_angle_max"] = float(ang[sp].max())
                            rec[f"{sp}_angle_min"] = float(ang[sp].min())
                            rec[f"{sp}_angles"] = json.dumps(ang[sp].round(2).tolist())
                        rows.append(rec)
            print(d, ptag, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "geometry_metrics.csv", index=False)
    pd.DataFrame(spec_rows).to_csv(OUT / "geometry_site_metrics.csv", index=False)


if __name__ == "__main__":
    main()
