"""Pilot v5 Stage 29: dense-Transformer reference (Qwen2.5-1.5B, FP32 replay, T2 codebook, query token).

  v5_s29.py smoke|explore|confirm DOMAIN

Layer validity is decided on calibration worlds only (namespace calib, worlds 0-99): for every candidate layer we
measure clean source / counterfactual accuracy and the target full-patch success; a cross-depth pair (i -> j) is run
only if layer j is a valid causal mediator (target patch >= 80 % of eligible items and eligible fraction >= 70 %).
Pairs (pre-registered): primary (7 -> 14), (14 -> 7); secondary (4 -> 11), (11 -> 4) (v2 quarter-boundary and
mid-quarter sites; 28 layers, d = 1536).
Conditions per pair: A (target patch), C = |t| unit(d_i) (norm-matched cross-depth oracle delta), R1 (radial double
matched), bases at the target layer (edtrain; B6 path 30 worlds x 5 points, B1 pooled clean 150 worlds, B10 delta PCA,
B11 random) with s: F3 F4 F6 F1x F2x, t: F3 F4 at rank 48 (+ F3 at the free rank, 16, 96 for B6 / B1), and an
amplitude sweep alpha in {.25 .5 .75 1} of A, C, R1, P_B6(s), P_B6(t).
Within-model comparisons only; differences to Ouro are not attributed to weight sharing.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import OUT, ROOT, Ctx5, basis_meta, build_bases, env, load_model, pair_inputs, r1_control, save_json  # noqa: E402
from looplens.v3.controls import seed_for  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

CAND = [2, 4, 7, 9, 11, 14, 16, 18, 21]
PAIRS = [(7, 14), (14, 7), (4, 11), (11, 4)]
ALPHAS = [0.25, 0.5, 0.75, 1.0]
RANK = 48


def L(l):
    return f"it1_L{l:02d}"


def main():
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    cfg = None
    if mode == "smoke":
        ns, ks, ncal = "confirm4", range(4), 20
    elif mode == "explore":
        ns, ks, ncal = "confirm4", range(48), 100
    else:
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage29"]["domains"]
        ns, ks, ncal = cfg["namespace"], range(cfg["n_worlds"]), 100
    ad = load_model("qwen32")
    tag = f"{mode}_{ns}_{d}_s29"
    sites = [L(l) for l in CAND]
    # ---- calibration validity (calib worlds only)
    cal = Ctx5(ad, d, "calib", range(ncal), sites)
    Rc = Runner5(cal.eng, cal.items, cal.clean, OUT, f"{tag}_calib", cal.vocab)
    for l in CAND:
        H = cal.S[L(l)][cal.valid]
        t = cal.S[L(l)][cal.part] - H
        Rc.add({"stage": 29, "cond": "A", "site": L(l), "src": l, "tgt": l}, cal.valid, H, t, t)
    for (i, j) in PAIRS:
        P = pair_inputs(cal, L(i), L(j))
        Rc.add({"stage": 29, "cond": "C", "site": L(j), "src": i, "tgt": j}, P["idx"], P["H"], P["s"], P["t"])
    Rc.save()
    rr = pd.read_parquet(OUT / f"{tag}_calib_runs.parquet").merge(pd.read_parquet(OUT / f"{tag}_calib_blocks.parquet"), on="block")
    elig = float(rr.groupby("item").eligible.first().mean())
    calib = rr[rr.eligible].groupby(["cond", "src", "tgt"]).success.mean().reset_index()
    valid_tgt = {int(r.tgt) for r in calib.itertuples() if r.cond == "A" and r.success >= 0.8 and elig >= 0.7}
    run_pairs = [p for p in PAIRS if p[1] in valid_tgt]
    info = {"mode": mode, "domain": d, "calib": cal.summary(), "calib_table": calib.to_dict("records"), "eligible_calib": elig,
            "valid_targets": sorted(valid_tgt), "run_pairs": run_pairs}
    print("calib", calib.to_string(), "run pairs", run_pairs, flush=True)
    del cal, Rc
    torch.cuda.empty_cache()
    # ---- training bases at every needed target layer
    tgts = sorted({j for _, j in run_pairs})
    srcs = sorted({i for i, _ in run_pairs})
    need = sorted(set(L(l) for l in tgts + srcs))
    tr = Ctx5(ad, d, "edtrain", range(150), [L(l) for l in tgts])
    te = Ctx5(ad, d, ns, ks, need)
    info.update(train=tr.summary(), test=te.summary())
    bases, metas = {}, []
    for j in tgts:
        tb = time.time()
        bases[j] = build_bases(tr, d, L(j), "v5-s29", cfgs=("G",), families=["B6_path", "B1_clean"],
                               nonfam=("B10_deltapca", "B11_random"))
        info[f"bases_sec_L{j}"] = time.time() - tb
        for name, b in bases[j].items():
            metas.append({"layer": j, **basis_meta(name, b, ad.d)})
    del tr
    torch.cuda.empty_cache()
    R = Runner5(te.eng, te.items, te.clean, OUT, tag, te.vocab)
    geo = []
    for (i, j) in run_pairs:
        P = pair_inputs(te, L(i), L(j))
        idx, H, t, s, q1, q2 = P["idx"], P["H"], P["t"], P["s"], P["q1"], P["q2"]
        meta = lambda cond, inp, basis="-", rank="-", alpha=1.0: {"stage": 29, "cond": cond, "input": inp, "basis": basis,  # noqa: E731
                                                                  "rank": str(rank), "alpha": alpha, "src": i, "tgt": j,
                                                                  "site": L(j)}
        r1 = r1_control(P, np.random.default_rng(seed_for(ns, d, "s29", i, j, "R1")))
        U6 = bases[j]["B6_path|G"]["U"][:RANK]
        for a in ALPHAS:
            for c, D in (("A", t), ("C", s), ("R1", r1), ("F3_B6", BB.proj(s, U6)), ("F3t_B6", BB.proj(t, U6))):
                R.add(meta(c, "t" if c in ("A", "F3t_B6") else "s", "B6_path|G" if "B6" in c else "-", RANK if "B6" in c else "-", a),
                      idx, H, a * D, t)
        for name, b in bases[j].items():
            for rank in [RANK, "free", 16, 96]:
                if rank == "free" and name.startswith("B11"):
                    continue
                rk = b["k_free"] if rank == "free" else rank
                U = b["U"][:rk]
                rng = np.random.default_rng(seed_for(ns, d, "s29", i, j, name, str(rank)))
                which = ["F3", "F4", "F6", "F1x", "F2x"] if rank == RANK else ["F3"]
                for c, D in BB.interventions_global(s, U, q1, q2, rng, which).items():
                    R.add(meta(c, "s", name, rank), idx, H, D, t)
                if rank == RANK:
                    R.add(meta("F3", "t", name, rank), idx, H, BB.proj(t, U), t)
                    R.add(meta("F4", "t", name, rank), idx, H, t - BB.proj(t, U), t)
                    g = BB.geometry_global(s, t, U, q1, q2, need_rprime=True)
                    geo.append(pd.DataFrame({"item": idx, "src": i, "tgt": j, "basis": name, **{k: v.astype(np.float32) for k, v in g.items()}}))
        print(f"  s29 {d} L{i}->L{j}: {len(R.blocks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    R.save()
    if geo:
        pd.concat(geo, ignore_index=True).to_parquet(OUT / f"{tag}_geometry.parquet", compression="zstd")
    pd.DataFrame(metas).to_csv(OUT / f"{tag}_bases.csv", index=False)
    info.update(n_runs=R.n_runs, inference_sec=R.t_inf, sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                env=env(ad), config_sha256=(cfg or {}).get("sha256_of_content"))
    save_json(OUT / f"{tag}_info.json", info)
    print("done", round(time.time() - t0), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
