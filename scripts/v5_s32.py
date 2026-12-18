"""Pilot v5 Stage 32: Ouro-2.6B functional replication (post site, T2, query token; L1 -> L3 and L3 -> L1).

  v5_s32.py smoke|explore|confirm DOMAIN

Conditions: A, C, R1; subspaces at the target loop:
  path_item  per-item R_path (v4: margin gradients at h + tau t, tau in {0 .25 .5 .75 1}, 99 % energy; oracle - uses t)
  local      per-item margin gradients at h (rank <= N - 1)
  B6_path    pooled path basis (edtrain, 30 worlds x 5 points; = v4 R_shared construction)   [rank 48 and free]
  B1_clean   pooled clean Jacobian (edtrain, 150 worlds)                                       [rank 48 and free]
  B10        uncentred delta PCA (edtrain, 150 worlds)                                         [rank 48 and free]
  B11        random orthonormal                                                                [rank 48]
Interventions: s: F3 F4 F6 F1x F2x; t: F3 F4. Hidden size 2048 (as 1.4B).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import TAUS, OUT, ROOT, Ctx5, basis_meta, build_bases, env, load_model, pair_inputs, post, r1_control, save_json  # noqa: E402
from looplens.v3.controls import norms, seed_for, unit  # noqa: E402
from looplens.v4.radial import energy_basis, extend_basis, interventions, orthonormal_rows, proj_rows  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

PAIRS = [(1, 3), (3, 1)]
RANK = 48


def pad(bl, dim):
    K = max(1, max(len(b) for b in bl))
    B = np.zeros((len(bl), K, dim))
    M = np.zeros((len(bl), K))
    for r, b in enumerate(bl):
        B[r, :len(b)] = b
        M[r, :len(b)] = 1
    return B, M


def main():
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    cfg = None
    if mode == "smoke":
        ns, ks = "confirm4", range(4)
    elif mode == "explore":
        ns, ks = "confirm4", range(32)
    else:
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage32"]["domains"]
        ns, ks = cfg["namespace"], range(cfg["stage32"]["n_worlds"])
    ad = load_model("o26")
    tag = f"{mode}_{ns}_{d}_s32"
    tr = Ctx5(ad, d, "edtrain", range(150), [post(1), post(3)])
    te = Ctx5(ad, d, ns, ks, [post(1), post(3)])
    info = {"mode": mode, "domain": d, "train": tr.summary(), "test": te.summary(), "hidden": ad.d}
    R = Runner5(te.eng, te.items, te.clean, OUT, tag, te.vocab)
    geo, metas = [], []
    for j in (3, 1):
        tb = time.time()
        bases = build_bases(tr, d, j, "v5-s32", cfgs=("G",), families=["B6_path", "B1_clean"], nonfam=("B10_deltapca", "B11_random"))
        info[f"bases_sec_loop{j}"] = time.time() - tb
        for name, b in bases.items():
            metas.append({"loop": j, **basis_meta(name, b, ad.d)})
        for (i, jj) in [p for p in PAIRS if p[1] == j]:
            P = pair_inputs(te, i, j)
            idx, H, t, s, q1, q2 = P["idx"], P["H"], P["t"], P["s"], P["q1"], P["q2"]
            meta = lambda cond, inp, basis="-", rank="-": {"stage": 32, "cond": cond, "input": inp, "basis": basis, "rank": str(rank),  # noqa: E731
                                                          "src": i, "tgt": j, "site": post(j)}
            R.add(meta("A", "t"), idx, H, t, t)
            R.add(meta("C", "s"), idx, H, s, t)
            R.add(meta("R1", "s"), idx, H, r1_control(P, np.random.default_rng(seed_for(ns, d, "s32", i, j, "R1"))), t)
            # per-item subspaces (oracle path uses t)
            tg = time.time()
            Hs = H[:, None] + np.array(TAUS)[None, :, None] * t[:, None]
            G, _ = te.eng.margin_grads(idx, post(j), Hs, te.own[idx], te.oth[idx])
            info[f"item_grad_sec_{i}{j}"] = time.time() - tg
            loc = [orthonormal_rows(G[r, 0].astype(np.float64), 1e-6)[0] for r in range(len(idx))]
            pth = [energy_basis(G[r].reshape(-1, G.shape[-1]).astype(np.float64), 0.99)[0] for r in range(len(idx))]
            del G
            for name, bl in (("local", loc), ("path_item", pth)):
                Bm, Mm = pad(bl, ad.d)
                Bx, Mx = extend_basis(Bm, Mm, q1, q2)
                rng = np.random.default_rng(seed_for(ns, d, "s32", i, j, name))
                F = interventions(s, t, H, Bm, Mm, Bx, Mx, q1, q2, rng, {"F1": 0, "F2": 0, "F5": 0, "F1x": 1, "F2x": 1})
                sin, tin = proj_rows(s, Bm, Mm), proj_rows(t, Bm, Mm)
                dims = Mm.sum(1).astype(int)
                for k_, c in (("F3_in_only", "F3"), ("F4_out_only", "F4"), ("F1x_keep_Rplus", "F1x"), ("F2x_rand_Rprime", "F2x")):
                    R.add(meta(c, "s", name, "item"), idx, H, F[k_][0], t)
                R.add(meta("F6", "s", name, "item"), idx, H, norms(s)[:, None] * unit(sin), t)
                R.add(meta("F3", "t", name, "item"), idx, H, tin, t)
                R.add(meta("F4", "t", name, "item"), idx, H, t - tin, t)
                geo.append(pd.DataFrame({"item": idx, "src": i, "tgt": j, "basis": name, "rank": "item", "dim": dims,
                                         "frac_s_in": (sin ** 2).sum(1) / (s ** 2).sum(1), "frac_t_in": (tin ** 2).sum(1) / (t ** 2).sum(1),
                                         "cos_sin_tin": (sin * tin).sum(1) / np.maximum(norms(sin) * norms(tin), 1e-300)}))
                del Bm, Bx, F
            for name, b in bases.items():
                for rank in (RANK, "free"):
                    if rank == "free" and name.startswith("B11"):
                        continue
                    rk = b["k_free"] if rank == "free" else rank
                    U = b["U"][:rk]
                    rng = np.random.default_rng(seed_for(ns, d, "s32", i, j, name, str(rank)))
                    for c, D in BB.interventions_global(s, U, q1, q2, rng, ["F3", "F4", "F6", "F1x", "F2x"]).items():
                        R.add(meta(c, "s", name, rank), idx, H, D, t)
                    R.add(meta("F3", "t", name, rank), idx, H, BB.proj(t, U), t)
                    R.add(meta("F4", "t", name, rank), idx, H, t - BB.proj(t, U), t)
                    g = BB.geometry_global(s, t, U, q1, q2, need_rprime=False)
                    geo.append(pd.DataFrame({"item": idx, "src": i, "tgt": j, "basis": name, "rank": str(rank), "dim": rk,
                                             **{k: v.astype(np.float32) for k, v in g.items()}}))
            print(f"  s32 {d} L{i}->L{j}: {len(R.blocks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    R.save()
    pd.concat(geo, ignore_index=True).to_parquet(OUT / f"{tag}_geometry.parquet", compression="zstd")
    pd.DataFrame(metas).to_csv(OUT / f"{tag}_bases.csv", index=False)
    info.update(n_runs=R.n_runs, inference_sec=R.t_inf, sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                env=env(ad), config_sha256=(cfg or {}).get("sha256_of_content"))
    save_json(OUT / f"{tag}_info.json", info)
    print("done", round(time.time() - t0), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
