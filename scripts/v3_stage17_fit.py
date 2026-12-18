"""Pilot v3 Stage 17 (CPU): shared vs loop-specific editors at post-norm and L12, plus operator geometry.

All editors are closed-form ridge-RRR fits on editor-train worlds 0-191; lambda per editor is chosen on validation worlds
192-239 by reconstruction MSE on the loops the editor is trained on. r = N-1.
Label budgets (pairs of the same world, query c -> succ c):
  192-world budget  M1, M2, M3(=LOLO23), M4, M5, M6, M7, M8, M9, M10, LOLO12, LOLO13
  3x192 budget      M1full (v1 editors), M2full, M9full
Writes cache/pilot_v3/stage17/specs_{d}.pt and results/pilot_v3/stage17/{fit_audit,geometry}_{d}.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import SITES  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import fit_select  # noqa: E402
from looplens.v2.core import GROUPS  # noqa: E402
from looplens.v3.controls import pca_subspace  # noqa: E402

torch.set_num_threads(16)
CACHE = ROOT / "cache/pilot_v3/stage17"
OUT = ROOT / "results/pilot_v3/stage17"
LOOPS = (1, 2, 3)


def ed_dict(e):
    return {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "rank": e.rank, "lam_rel": e.lam_rel}


def op(ed):
    """Full affine operator of an editor: delta(h) = h W + b."""
    W = ed["left"] @ ed["right"]
    return W, ed["my"] - ed["mx"] @ W


def n_params_lr(ed, d):
    return int(ed["left"].size + ed["right"].size + 2 * d)


def principal_cos(A, B):
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)


def erank(s):
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main(d):
    t0 = time.time()
    C = len(CLASSES[d])
    r = C - 1
    meta = json.loads((ROOT / f"cache/stage4/edtrain_{d}_items.json").read_text())["items"]
    S = np.load(ROOT / f"cache/stage4/edtrain_{d}_states.npy", mmap_mode="r")
    fit_v1 = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    wid = np.array([int(m["world_id"].split("-")[-1]) for m in meta])
    key = {(m["world_id"], m["query"]): i for i, m in enumerate(meta)}
    part = np.array([key[(m["world_id"], m["target"])] for m in meta])
    valid = np.array([meta[i]["qpos"] == meta[part[i]]["qpos"] for i in range(len(meta))])
    fit_w, val_w = (wid < 192) & valid, (wid >= 192) & valid
    specs, audit, geom = {}, {}, {}
    for g, ss in GROUPS.items():
        X = {t: np.asarray(S[SITES.index(ss[t - 1]), :, 0], np.float64) for t in LOOPS}
        allfit = wid < 192
        stats = {t: {"mu": X[t][allfit].mean(0),
                     "rms": float(np.sqrt(((X[t][allfit] - X[t][allfit].mean(0)) ** 2).sum(1).mean()))} for t in LOOPS}

        def pairs(lw, norm=False):
            A, Bm = [], []
            for t, m in lw:
                ii = np.where(m)[0]
                xa, xb = X[t][ii], X[t][part[ii]]
                if norm:
                    xa, xb = (xa - stats[t]["mu"]) / stats[t]["rms"], (xb - stats[t]["mu"]) / stats[t]["rms"]
                A.append(xa); Bm.append(xb)
            return np.concatenate(A), np.concatenate(Bm)

        def train(name, lw, val_loops, rank, norm=False):
            ts = time.time()
            Xa, Xb = pairs(lw, norm)
            Va, Vb = pairs([(t, val_w) for t in val_loops], norm)
            eds, vmse = fit_select(Xa, Xb, Va, Vb, [rank])
            e = ed_dict(eds[rank])
            uw = sorted({int(w) for t, m in lw for w in wid[m]})
            audit[f"{g}|{name}"] = {"loops": [t for t, _ in lw], "n_pairs": int(len(Xa)),
                                    "pairs_per_loop": {t: int(m.sum()) for t, m in lw}, "unique_worlds": len(uw),
                                    "rank": rank, "lam_rel": e["lam_rel"], "val_mse": vmse[rank],
                                    "val_loops": list(val_loops), "val_pairs": int(len(Va)), "normalised": norm,
                                    "params": n_params_lr(e, X[1].shape[1]), "sec": round(time.time() - ts, 1)}
            return e

        k3 = {t: fit_w & (wid % 3 == t - 1) for t in LOOPS}
        k2 = lambda a, b: {a: fit_w & (wid % 2 == 0), b: fit_w & (wid % 2 == 1)}  # noqa: E731
        M1 = {t: train(f"M1_t{t}", [(t, k3[t])], [t], r) for t in LOOPS}
        M7 = {t: train(f"M7_t{t}", [(t, k3[t])], [t], 2 * r) for t in LOOPS}
        M2 = train("M2", [(t, k3[t]) for t in LOOPS], LOOPS, r)
        M2full = train("M2full", [(t, fit_w) for t in LOOPS], LOOPS, r)
        M6 = train("M6", [(t, k3[t]) for t in LOOPS], LOOPS, 2 * r)
        M8 = train("M8", [(t, k3[t]) for t in LOOPS], LOOPS, 3 * r)
        M5 = train("M5", [(t, k3[t]) for t in LOOPS], LOOPS, r, norm=True)
        M5 = {**M5, "norm": True, "stats": stats}
        k23 = {2: fit_w & (wid % 3 == 1), 3: fit_w & (wid % 3 == 2)}
        M4_23 = train("M4_t23", [(2, k23[2]), (3, k23[3])], [2, 3], r)
        lolo = {}
        for a, b in ((1, 2), (1, 3), (2, 3)):
            kk = k2(a, b)
            lolo[(a, b)] = train(f"LOLO{a}{b}", [(a, kk[a]), (b, kk[b])], [a, b], r)
        M1full = {t: dict(fit_v1["editors"][ss[t - 1]][r]) for t in LOOPS}
        for t in LOOPS:
            audit[f"{g}|M1full_t{t}"] = {"loops": [t], "n_pairs": int(fit_w.sum()), "unique_worlds": 192, "rank": r,
                                         "lam_rel": M1full[t]["lam_rel"], "source": "v1 cache/stage4/fit editors",
                                         "params": n_params_lr(M1full[t], X[1].shape[1])}
        # averaged full affine operators (not U/V)
        opsM1 = {t: op(M1[t]) for t in LOOPS}
        opsF = {t: op(M1full[t]) for t in LOOPS}
        avg = lambda ops, ts: {"W": np.mean([ops[t][0] for t in ts], 0), "b": np.mean([ops[t][1] for t in ts], 0)}  # noqa: E731
        M9, M9full = avg(opsM1, LOOPS), avg(opsF, LOOPS)
        # shared bases + per-loop cores from the M1 operators (closed form), k = r
        Wcat_in = np.concatenate([opsM1[t][0] for t in LOOPS], 1)    # [d, 3d]  input space = column space
        Wcat_out = np.concatenate([opsM1[t][0] for t in LOOPS], 0)   # [3d, d] output space = row space
        Vin = np.linalg.svd(Wcat_in, full_matrices=False)[0][:, :r]
        Uout = np.linalg.svd(Wcat_out, full_matrices=False)[2][:r].T
        M10 = {"Vin": Vin, "Uout": Uout, "D": {t: Vin.T @ opsM1[t][0] @ Uout for t in LOOPS},
               "mx": {t: M1[t]["mx"] for t in LOOPS}, "my": {t: M1[t]["my"] for t in LOOPS}}
        dim = X[1].shape[1]
        audit[f"{g}|M9"] = {"definition": "mean of M1 full operators W=LR and biases", "params": dim * dim + dim}
        audit[f"{g}|M9full"] = {"definition": "mean of M1full full operators", "params": dim * dim + dim}
        audit[f"{g}|M10"] = {"definition": "shared Vin/Uout (top-r singular subspaces of the M1 operators) + per-loop r x r cores",
                             "params": 2 * dim * r + 3 * r * r + 3 * 2 * dim}
        for t in LOOPS:
            specs[(g, "M1", t)] = M1[t]
            specs[(g, "M1full", t)] = M1full[t]
            specs[(g, "M2", t)] = M2
            specs[(g, "M2full", t)] = M2full
            specs[(g, "M3_LOLO23", t)] = lolo[(2, 3)]
            specs[(g, "LOLO12", t)] = lolo[(1, 2)]
            specs[(g, "LOLO13", t)] = lolo[(1, 3)]
            specs[(g, "M4", t)] = M1[1] if t == 1 else M4_23
            specs[(g, "M5", t)] = M5
            specs[(g, "M6", t)] = M6
            specs[(g, "M7", t)] = M7[t]
            specs[(g, "M8", t)] = M8
            specs[(g, "M9", t)] = M9
            specs[(g, "M9full", t)] = M9full
            specs[(g, "M10", t)] = M10
            for a in LOOPS:
                if a != t:
                    specs[(g, f"X_M1t{a}", t)] = M1[a]  # direct application of another loop's M1 editor
        for (a, b), held in (((1, 2), 3), ((1, 3), 2), ((2, 3), 1)):
            specs[(g, "AVG_train_loops", held)] = avg(opsM1, (a, b))
        # ---------------------------------------------------------------- geometry
        G = {}
        for lab, ops, eds in (("M1full", opsF, M1full), ("M1", opsM1, M1)):
            rows = {}
            for a in LOOPS:
                for b in LOOPS:
                    if a < b:
                        Wa, Wb = ops[a][0], ops[b][0]
                        ci = principal_cos(eds[a]["left"], eds[b]["left"])
                        co = principal_cos(eds[a]["right"].T, eds[b]["right"].T)
                        rows[f"{a}-{b}"] = {"frob_cos": float((Wa * Wb).sum() / (np.linalg.norm(Wa) * np.linalg.norm(Wb))),
                                            "in_angles_deg": np.degrees(np.arccos(ci)).round(2).tolist(),
                                            "out_angles_deg": np.degrees(np.arccos(co)).round(2).tolist(),
                                            "in_mean_deg": float(np.degrees(np.arccos(ci)).mean()),
                                            "out_mean_deg": float(np.degrees(np.arccos(co)).mean())}
            Wi = np.concatenate([ops[t][0] for t in LOOPS], 1)
            Wo = np.concatenate([ops[t][0] for t in LOOPS], 0)
            U_, s_in, _ = np.linalg.svd(Wi, full_matrices=False)
            _, s_out, Vt_ = np.linalg.svd(Wo, full_matrices=False)
            resid = {}
            for k in (r, 2 * r, 3 * r):
                Pi, Po = U_[:, :k], Vt_[:k].T
                resid[k] = {t: float(np.linalg.norm(ops[t][0] - Pi @ (Pi.T @ ops[t][0] @ Po) @ Po.T) /
                                     np.linalg.norm(ops[t][0])) for t in LOOPS}
            G[lab] = {"pairs": rows, "joint_erank_in": erank(s_in[: 3 * r]), "joint_erank_out": erank(s_out[: 3 * r]),
                      "erank_each": {t: erank(np.linalg.svd(ops[t][0], compute_uv=False)[:r]) for t in LOOPS},
                      "joint_sv_in": (s_in[: 3 * r] / s_in[0]).round(4).tolist(),
                      "shared_residual": resid, "gain_fro": {t: float(np.linalg.norm(ops[t][0])) for t in LOOPS}}
        # semantic delta subspace overlap (training deltas, top-r PCA)
        Ps = {t: pca_subspace(X[t][part[fit_w]] - X[t][fit_w], 0.999, r)[0] for t in LOOPS}
        G["semantic_delta_subspace"] = {f"{a}-{b}": np.degrees(np.arccos(principal_cos(Ps[a], Ps[b]))).round(2).tolist()
                                        for a in LOOPS for b in LOOPS if a < b}
        geom[g] = G
        print(d, g, "done", f"{time.time() - t0:.0f}s", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"specs": specs, "rank": r}, CACHE / f"specs_{d}.pt")
    (OUT / f"fit_audit_{d}.json").write_text(json.dumps(audit, indent=1, default=str))
    (OUT / f"geometry_{d}.json").write_text(json.dumps(geom, indent=1, default=str))
    print(d, "saved", len(specs), "specs", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for dd in sys.argv[1:] or ["weekday", "month", "symbol"]:
        main(dd)
