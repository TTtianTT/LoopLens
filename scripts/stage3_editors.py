"""Stage 3: cross-iteration semantic editing on Stage-1 minimal pairs (CPU).

Editors E_i(h) = h + (h - mx) L R + my  (ridge-RRR, lambda per rank chosen by validation MSE at the
SOURCE site only) are trained at site i on (h_source_i, h_target_i) pairs at position P1, then applied
to h_j at every site j of the same type (post-norm loops 1-4; layer-12 loops 1-4).
Readers: per-site ridge probes trained on clean states (train split), frozen.
Reference ranks (pre-specified, not selected): N-1 (weekday 6, month 11, integer 19, symbol 11).
Seeds 42/43/44 = 80% training-scene subsamples.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import DomainData  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import RRRSolver, fit_select  # noqa: E402
from looplens.probes.ridge import RidgeOVR  # noqa: E402

import os  # noqa: E402

torch.set_num_threads(16)
# Sensitivity mode: LOOPLENS_LAMGRID="1e-3,1e-2,0.1,1,10,100" LOOPLENS_SEEDS=42 LOOPLENS_TAG=lamwide
LAMS = [float(x) for x in os.environ["LOOPLENS_LAMGRID"].split(",")] if os.environ.get("LOOPLENS_LAMGRID") else None
TAG = os.environ.get("LOOPLENS_TAG", "")
OUT = ROOT / "results/pilot_v1/stage3" / (f"sensitivity_{TAG}" if TAG else "")
(OUT / "persample").mkdir(parents=True, exist_ok=True)
SEEDS = [int(x) for x in os.environ.get("LOOPLENS_SEEDS", "42,43,44").split(",")]
SITE_GROUPS = {"post": ["it1_post", "it2_post", "it3_post", "it4_post"],
               "L12": ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]}
BASE_RANKS = [2, 4, 6, 8, 11, 16, 32]
DOMAINS = sys.argv[1:] or ["weekday", "month", "integer", "symbol"]


def ranks_for(N):
    return sorted(set(BASE_RANKS) | {N - 1, N - 2, 0})


def subsample(dd, idx, seed, frac=0.8):
    scenes = sorted({dd.rows[i]["scene_id"] for i in idx})
    keep = set(np.random.default_rng(seed).choice(scenes, size=int(round(frac * len(scenes))), replace=False))
    return np.array([i for i in idx if dd.rows[i]["scene_id"] in keep])


def cos_rows(a, b):
    return np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def metrics(h_new, h, ht, reader, y_tgt, y_src):
    pred = reader.predict(h_new)
    dtrue = ht - h
    dn = h_new - h
    return {
        "success": (pred == y_tgt).astype(float), "retain_source": (pred == y_src).astype(float),
        "delta_cos": cos_rows(dn, dtrue), "rel_err": np.linalg.norm(h_new - ht, axis=1) / (np.linalg.norm(dtrue, axis=1) + 1e-12),
        "state_cos": cos_rows(h_new, ht), "update_norm_ratio": np.linalg.norm(dn, axis=1) / (np.linalg.norm(dtrue, axis=1) + 1e-12),
    }


def run_domain(d):
    dd = DomainData(d)
    C = len(CLASSES[d])
    ref = C - 1
    ranks = ranks_for(C)
    tr_all, va, te = dd.idx("explicit", "train"), dd.idx("explicit", "val"), dd.idx("explicit", "test")
    va_p, te_p = dd.pair_index(va), dd.pair_index(te)
    te_pp = dd.pair_index(te_p)  # two-step target
    y_src, y_tgt, y_tgt2 = dd.labels(te), dd.labels(te_p), dd.labels(te_pp)
    rows, sweep, diag = [], [], []
    for seed in SEEDS:
        tr = subsample(dd, tr_all, seed)
        tr_p = dd.pair_index(tr)
        rng = np.random.default_rng(seed + 7)
        persample = {}
        for gname, sites in SITE_GROUPS.items():
            X = {s: (dd.X(s, tr, 0), dd.X(s, tr_p, 0)) for s in sites}
            V = {s: (dd.X(s, va, 0), dd.X(s, va_p, 0)) for s in sites}
            T = {s: (dd.X(s, te, 0), dd.X(s, te_p, 0), dd.X(s, te_pp, 0)) for s in sites}
            readers = {s: RidgeOVR(X[s][0], dd.labels(tr), C).select(V[s][0], dd.labels(va)) for s in sites}
            eds, shuf, norms, cmd = {}, {}, {}, {}
            for s in sites:
                eds[s], vmse = fit_select(X[s][0], X[s][1], V[s][0], V[s][1], ranks, **({'lam_grid': LAMS} if LAMS else {}))
                perm = rng.permutation(len(tr))
                shuf[s] = fit_select(X[s][0], X[s][1][perm], V[s][0], V[s][1], [ref], **({'lam_grid': LAMS} if LAMS else {}))[0][ref]
                norms[s] = float(np.linalg.norm(X[s][0], axis=1).mean())
                dtrain = X[s][1] - X[s][0]
                # class-conditional mean delta (oracle: uses the source label at test time)
                mu = np.stack([X[s][0][dd.labels(tr) == c].mean(0) for c in range(C)])
                cmd[s] = mu
                for r in ranks:
                    e = eds[s][r]
                    Bm = e.left @ e.right
                    sv = np.linalg.svd(Bm, compute_uv=False) if r > 0 else np.zeros(1)
                    tr_mse = float(np.mean((e.delta(X[s][0]) - dtrain) ** 2))
                    diag.append(dict(domain=d, seed=seed, site=s, rank=r, lam_rel=e.lam_rel,
                                     numerical_rank=int((sv > sv.max() * 1e-8).sum()) if r > 0 else 0,
                                     train_r2=1 - tr_mse / float(np.mean((dtrain - dtrain.mean(0)) ** 2)),
                                     val_r2=1 - vmse[r] / float(np.mean(((V[s][1] - V[s][0]) - (V[s][1] - V[s][0]).mean(0)) ** 2)),
                                     state_norm=norms[s], delta_norm=float(np.linalg.norm(dtrain, axis=1).mean())))
            for j in sites:
                h, ht, ht2 = T[j]
                R = readers[j]
                u = rng.normal(size=h.shape)
                u /= np.linalg.norm(u, axis=1, keepdims=True)
                base = {"identity": h, "full_patch": ht,
                        "random_normmatched": h + np.linalg.norm(eds[j][ref].delta(h), axis=1, keepdims=True) * u}
                for m, hn in base.items():
                    rec = metrics(hn, h, ht, R, y_tgt, y_src)
                    rows.append(dict(domain=d, seed=seed, group=gname, method=m, src="-", tgt=j, rank=-1,
                                     **{k: float(np.mean(v)) for k, v in rec.items()}))
                    persample[(m, "-", j, -1)] = rec["success"]
                for i in sites:
                    kind = "native" if i == j else "direct"
                    ratio = norms[i] / norms[j]
                    for r in ranks:
                        e = eds[i][r]
                        hn = e(h)
                        rec = metrics(hn, h, ht, R, y_tgt, y_src)
                        two = R.predict(e(hn))
                        rec2 = {"two_step_success": (two == y_tgt2).astype(float),
                                "two_step_rel_err": np.linalg.norm(e(hn) - ht2, axis=1) / (np.linalg.norm(ht2 - h, axis=1) + 1e-12)}
                        m = "mean_delta" if r == 0 else "editor"
                        rec_row = dict(domain=d, seed=seed, group=gname, method=f"{m}_{kind}", src=i, tgt=j, rank=r,
                                       **{k: float(np.mean(v)) for k, v in rec.items()},
                                       **{k: float(np.mean(v)) for k, v in rec2.items()})
                        sweep.append(rec_row)
                        persample[(f"{m}_{kind}", i, j, r)] = rec["success"]
                        persample[(f"{m}_{kind}_2step", i, j, r)] = rec2["two_step_success"]
                        if r in (0, ref):
                            rows.append(rec_row)
                    # scalar norm matching: map h_j into source scale, edit, scale delta back
                    e = eds[i][ref]
                    z = h * ratio
                    hn = h + (e(z) - z) / ratio
                    rec = metrics(hn, h, ht, R, y_tgt, y_src)
                    rows.append(dict(domain=d, seed=seed, group=gname, method=f"scalar_normmatch_{kind}", src=i, tgt=j,
                                     rank=ref, **{k: float(np.mean(v)) for k, v in rec.items()}))
                    persample[(f"scalar_normmatch_{kind}", i, j, ref)] = rec["success"]
                    hn = shuf[i](h)
                    rec = metrics(hn, h, ht, R, y_tgt, y_src)
                    rows.append(dict(domain=d, seed=seed, group=gname, method=f"shuffled_target_{kind}", src=i, tgt=j,
                                     rank=ref, **{k: float(np.mean(v)) for k, v in rec.items()}))
                    persample[(f"shuffled_target_{kind}", i, j, ref)] = rec["success"]
                    hn = h + (cmd[i][y_tgt] - cmd[i][y_src])
                    rec = metrics(hn, h, ht, R, y_tgt, y_src)
                    rows.append(dict(domain=d, seed=seed, group=gname, method=f"class_mean_delta_oracle_{kind}", src=i,
                                     tgt=j, rank=-1, **{k: float(np.mean(v)) for k, v in rec.items()}))
                    persample[(f"class_mean_delta_oracle_{kind}", i, j, -1)] = rec["success"]
        keys = list(persample)
        np.savez_compressed(OUT / "persample" / f"{d}_seed{seed}.npz", keys=np.array([json.dumps(k) for k in keys]),
                            success=np.stack([persample[k] for k in keys]), sample_ids=np.array(dd.field(te, "sample_id")),
                            scene=np.array(dd.field(te, "scene_id")), family=np.array(dd.field(te, "template_family")))
        print(d, seed, "done", flush=True)
    return rows, sweep, diag


def main():
    t0 = time.time()
    R, S, D = [], [], []
    for d in DOMAINS:
        r, s, dg = run_domain(d)
        R += r; S += s; D += dg
        pd.DataFrame(R).to_csv(OUT / "editor_transfer.csv", index=False)
        pd.DataFrame(S).to_csv(OUT / "editor_rank_sweep.csv", index=False)
        pd.DataFrame(D).to_csv(OUT / "editor_fit_diagnostics.csv", index=False)
        print(d, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
