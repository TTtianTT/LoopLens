"""Pilot v5 Stage 26: is the counterfactual path needed for the functional subspace? (Ouro-1.4B, post site, T2, query token)

  v5_s26.py smoke   DOMAIN          # confirm4 worlds 0-3, training families on edtrain (timing)
  v5_s26.py explore DOMAIN [N]      # confirm4 worlds 0..N-1 (default 48): exploration, never confirmation data
  v5_s26.py confirm DOMAIN          # confirm5 worlds 0-299 with the frozen config (hash-verified at start)

Bases for target loop j (all from edtrain worlds; no evaluation data) - see v5_common.GRAD_FAMILIES:
  B0 local (per evaluation item, margin gradients at its clean h; rank <= N - 1)
  B1 pooled clean (tau 0), B2 endpoint (tau 1), B3 midpoint (tau .5), B4 start + end, B5 interior (.25 .5 .75),
  B6 full path (0 .25 .5 .75 1) = v4 R_shared construction, B7 random iso path (|z| = |t|), B7c covariance-matched
  random path, B8 wrong-class path (h_A -> h_C, C not succ A), B9 other-world same-class path,
  B10 uncentred delta PCA, B11 random orthonormal, B12 centred clean-activation PCA, B13 ridge-RRR editor output space.
Data configurations: W = same training worlds (0-29) for every family (Exp A free rank / Exp C fixed rank);
G = same reverse-mode gradient budget, 150 world-points per family = 30 worlds x 5 points (Exp B / Exp D), realised with
more independent worlds for families with fewer points per state (never repeated gradients); non-gradient families use
30 (W) or 150 (G) worlds.
Inputs: s = C = |t| unit(d_i) (norm-matched source oracle) and t (target oracle). Rank schedule:
  full (48 and the v4 free rank = 90 % energy <= 64): s: F1 F2 F3 F4 F6 F1x F2x; t: F3 F4 F6
  core (16 32 64): s: F3 F4 F6; t: F3          sweep (4 8 12 24 96 128): s: F3 F4; t: F3
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import (CACHE, OUT, ROOT, Ctx5, basis_meta, build_bases, env, load_model, pair_inputs, post,  # noqa: E402
                       r1_control, save_json)
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v3.controls import norms, seed_for, unit  # noqa: E402
from looplens.v4.radial import extend_basis, interventions, orthonormal_rows, proj_rows  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

PAIRS = [(1, 3), (3, 1)]
FULL_S, FULL_T = ["F1", "F2", "F3", "F4", "F6", "F1x", "F2x"], ["F3", "F4", "F6"]
CORE_S, CORE_T = ["F3", "F4", "F6"], ["F3"]
SWEEP_S, SWEEP_T = ["F3", "F4"], ["F3"]
SCHED = [("full", 48), ("full", "free")] + [("core", r) for r in (16, 32, 64)] + [("sweep", r) for r in (4, 8, 12, 24, 96, 128)]
TRAIN_WORLDS = 150


def local_basis(te, idx, j):
    G, _ = te.eng.margin_grads(idx, post(j), te.S[post(j)][idx][:, None], te.own[idx], te.oth[idx])
    Bl = [orthonormal_rows(G[r, 0].astype(np.float64), 1e-6) for r in range(len(idx))]
    K = max(b[2] for b in Bl)
    Bm = np.zeros((len(idx), K, G.shape[-1]))
    Mm = np.zeros((len(idx), K))
    for r, (b, _, rk) in enumerate(Bl):
        Bm[r, :rk] = b
        Mm[r, :rk] = 1
    return Bm, Mm


def main():
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    cfg = None
    if mode == "smoke":
        ns, ks = "confirm4", range(4)
    elif mode == "explore":
        ns, ks = "confirm4", range(int(sys.argv[3]) if len(sys.argv) > 3 else 48)
    else:
        import json
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage26"]["domains"]
        ns, ks = cfg["namespace"], range(cfg["n_worlds"])
    ad = load_model("o14")
    tag = f"{mode}_{ns}_{d}_s26"
    tr = Ctx5(ad, d, "edtrain", range(TRAIN_WORLDS), [post(1), post(3)])
    te = Ctx5(ad, d, ns, ks, [post(1), post(2), post(3)])
    info = {"mode": mode, "domain": d, "train": tr.summary(), "test": te.summary(), "pairs": PAIRS, "sched": SCHED}
    print("contexts", info["train"], info["test"], flush=True)
    fit_v1 = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    r = len(CLASSES[d]) - 1
    R = Runner5(te.eng, te.items, te.clean, OUT, tag, te.vocab)
    geo, metas = [], []
    for j in sorted({p[1] for p in PAIRS}, reverse=True):
        tb = time.time()
        lam = fit_v1["editors"][post(j)][r]["lam_rel"]
        bases = build_bases(tr, d, j, "v5-s26", lam_rel=lam)
        info[f"bases_sec_loop{j}"] = time.time() - tb
        for name, b in bases.items():
            metas.append({"loop": j, **basis_meta(name, b, ad.d)})
        print(f"  loop {j}: {len(bases)} bases in {time.time() - tb:.0f}s", flush=True)
        np.savez_compressed(CACHE / f"{tag}_bases_loop{j}.npz", **{k.replace("|", "__"): v["U"][:128].astype(np.float32)
                                                                     for k, v in bases.items()})
        for (i, jj) in [p for p in PAIRS if p[1] == j]:
            P = pair_inputs(te, i, j)
            idx, H, t, s, q1, q2 = P["idx"], P["H"], P["t"], P["s"], P["q1"], P["q2"]
            n = len(idx)
            meta = lambda cond, inp, basis="-", cfg_="-", rank="-", reff=-1: {  # noqa: E731
                "stage": 26, "cond": cond, "input": inp, "basis": basis, "cfg": cfg_, "rank": str(rank), "r_eff": reff,
                "src": i, "tgt": j, "site": post(j)}
            R.add(meta("A", "t"), idx, H, t, t)
            R.add(meta("C", "s"), idx, H, s, t)
            R.add(meta("R1", "s"), idx, H, r1_control(P, np.random.default_rng(seed_for(ns, d, "s26", i, j, "R1"))), t)
            # B0 local (per item)
            tl = time.time()
            Bm, Mm = local_basis(te, idx, j)
            info[f"local_grad_sec_{i}{j}"] = time.time() - tl
            Bx, Mx = extend_basis(Bm, Mm, q1, q2)
            rng = np.random.default_rng(seed_for(ns, d, "s26", i, j, "B0"))
            F = interventions(s, t, H, Bm, Mm, Bx, Mx, q1, q2, rng, {"F1": 1, "F2": 1, "F5": 0, "F1x": 1, "F2x": 1})
            sin, tin = proj_rows(s, Bm, Mm), proj_rows(t, Bm, Mm)
            ren = {"F1_keep_in": "F1", "F2_keep_out": "F2", "F3_in_only": "F3", "F4_out_only": "F4", "F1x_keep_Rplus": "F1x",
                   "F2x_rand_Rprime": "F2x"}
            rk = Mm.sum(1).astype(int)
            for k_, lst in F.items():
                if k_ in ren and lst:
                    R.add(meta(ren[k_], "s", "B0_local", "-", "N-1", int(np.median(rk))), idx, H, lst[0], t)
            R.add(meta("F6", "s", "B0_local", "-", "N-1", int(np.median(rk))), idx, H, norms(s)[:, None] * unit(sin), t)
            R.add(meta("F3", "t", "B0_local", "-", "N-1", int(np.median(rk))), idx, H, tin, t)
            R.add(meta("F4", "t", "B0_local", "-", "N-1", int(np.median(rk))), idx, H, t - tin, t)
            R.add(meta("F6", "t", "B0_local", "-", "N-1", int(np.median(rk))), idx, H, norms(t)[:, None] * unit(tin), t)
            sx = proj_rows(s, Bx, Mx)
            geo.append(pd.DataFrame({"item": idx, "src": i, "tgt": j, "basis": "B0_local", "cfg": "-", "rank": "N-1",
                                     "r_eff": rk, "frac_s_in": (sin ** 2).sum(1) / (s ** 2).sum(1),
                                     "frac_t_in": (tin ** 2).sum(1) / (t ** 2).sum(1),
                                     "cos_sin_tin": (sin * tin).sum(1) / np.maximum(norms(sin) * norms(tin), 1e-300),
                                     "frac_s_Rprime": (sx ** 2).sum(1) / (s ** 2).sum(1)}))
            del Bm, Bx, F
            # pooled bases
            for name, b in bases.items():
                fam, cfg_ = name.split("|")
                if cfg_ == "G" and bases[name] is bases.get(f"{fam}|W"):
                    continue   # identical to W (5-point families): evaluated once, reported under both
                nr = int(b.get("num_rank_1e-6", BB.KMAX))
                for kind, rank in SCHED:
                    if rank == "free" and fam == "B11_random":
                        continue
                    rr = b["k_free"] if rank == "free" else rank
                    if rr > nr or rr > len(b["U"]):
                        continue
                    U = b["U"][:rr]
                    which_s, which_t = {"full": (FULL_S, FULL_T), "core": (CORE_S, CORE_T), "sweep": (SWEEP_S, SWEEP_T)}[kind]
                    rng = np.random.default_rng(seed_for(ns, d, "s26", i, j, fam, cfg_, str(rank)))
                    Fs = BB.interventions_global(s, U, q1, q2, rng, which_s)
                    Ft = BB.interventions_global(t, U, q1, q2, rng, which_t)
                    for c, D in Fs.items():
                        R.add(meta(c, "s", fam, cfg_, rank, rr), idx, H, D, t)
                    for c, D in Ft.items():
                        R.add(meta(c, "t", fam, cfg_, rank, rr), idx, H, D, t)
                    g = BB.geometry_global(s, t, U, q1, q2, need_rprime=kind == "full")
                    geo.append(pd.DataFrame({"item": idx, "src": i, "tgt": j, "basis": fam, "cfg": cfg_, "rank": str(rank),
                                             "r_eff": rr, **{k: v.astype(np.float32) for k, v in g.items()}}))
                print(f"  s26 {d} L{i}->L{j} {name}: {len(R.blocks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    R.save()
    pd.concat(geo, ignore_index=True).to_parquet(OUT / f"{tag}_geometry.parquet", compression="zstd")
    pd.DataFrame(metas).to_csv(OUT / f"{tag}_bases.csv", index=False)
    info.update(n_runs=R.n_runs, inference_sec=R.t_inf, sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                env=env(ad), config_sha256=(cfg or {}).get("sha256_of_content"),
                grad_cache={f"{k[0]}|{k[1]}|{k[2]}": {"n": len(v[0]), "sec": v[2]} for k, v in tr._g.items() if k[0] != "dir"})
    save_json(OUT / f"{tag}_info.json", info)
    print("done", round(time.time() - t0), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
