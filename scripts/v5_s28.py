"""Pilot v5 Stage 28: non-oracle functional editing with the frozen v1 editors (Ouro-1.4B, post, T2, query token).

  v5_s28.py smoke|explore|confirm DOMAIN [N]

Test-time information: N0-N11 use only the clean states of the test prompt (h_i, h_j) and frozen artifacts fitted on
edtrain worlds (editors: v1 ridge-RRR rank N-1, lam on edtrain 192-239; N1 scalar: v2 validation-selected; M2: v3
shared editor; bases: edtrain 0-149 gradients/states). The functional basis is *trained* with semantic counterfactual
supervision (edtrain successor pairs), so the method is supervised at training time but label-free at test time.
O1-O3 use the target-loop / source-loop counterfactual states of the test item (oracle references, reported apart).

  N0 native E_j(h_j)              N1 a_val * N0                N2 direct E_i(h_j)
  N3 transplant E_i(h_i)          N4 S3: a * E_i(h_i), a = |h_j| / |h_i|
  N5 S3 + P_R (R = B6 path basis, rank 48)                     N5n = N5 rescaled to |N4|
  N4s = N4 rescaled to |N5| (scalar shrinkage of the unprojected update to the projected norm)
  N6 S3 + P_PCA (B10 delta PCA)   N7 S3 + P_rand (B11)          N8 S3 + P_clean (B1 pooled clean Jacobian)
  N6m / N7m / N8m = N6 / N7 / N8 rescaled to |N5| (equal output norm)
  N9 P_R(N0)  N9n = N9 rescaled to |N0|     N10 M2 shared editor     N11 P_R(N10)
  L48 low-dim native editor U_R (W h + b), rank 48 (ridge, lam on edtrain 192-239);  RRR48 native RRR rank 48
  O1 C (= |t| unit(d_i))  O2 P_R(C)  O3 target patch t
Rank sweep of N5 / N6 / N7 / N8 over RANKS. Deployment pairs i < j; reverse pairs are offline mechanism analysis.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import CACHE, OUT, ROOT, Ctx5, basis_meta, build_bases, env, load_model, pair_inputs, post, save_json  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import RRRSolver, fit_select  # noqa: E402
from looplens.v2.core import editor_delta  # noqa: E402
from looplens.v3.controls import norms, unit  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

DEPLOY = [(1, 2), (1, 3), (2, 3)]
OFFLINE = [(3, 1), (2, 1), (3, 2)]
RANK = 48
LAM_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def apply_spec(spec, H):
    return editor_delta(spec, H)


def resc(X, ref):
    return norms(ref)[:, None] * unit(X)


def lowdim_editor(Xtr, Ytr, Xva, Yva, U):
    """delta = U^T (W h + b) with W [r, d] ridge-fitted to the in-basis coordinates of the target delta; lam on val."""
    Ztr, Zva = Ytr @ U.T, Yva @ U.T
    mx, mz = Xtr.mean(0), Ztr.mean(0)
    Xc = Xtr - mx
    S = Xc.T @ Xc / len(Xc)
    Sxz = Xc.T @ (Ztr - mz) / len(Xc)
    tr = np.trace(S) / S.shape[0]
    best = None
    for lam in LAM_GRID:
        W = np.linalg.solve(S + lam * tr * np.eye(len(S)), Sxz)
        mse = float((((Xva - mx) @ W + mz) @ U - Yva).__pow__(2).mean())
        if best is None or mse < best[0]:
            best = (mse, lam, W)
    return {"W": best[2], "mx": mx, "mz": mz, "U": U, "lam_rel": best[1], "val_mse": best[0]}


def lowdim_delta(ed, H):
    return ((H - ed["mx"]) @ ed["W"] + ed["mz"]) @ ed["U"]


def main():
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    cfg = None
    if mode == "smoke":
        ns, ks = "confirm4", range(4)
    elif mode == "explore":
        ns, ks = "confirm4", range(int(sys.argv[3]) if len(sys.argv) > 3 else 48)
    else:
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage28"]["domains"]
        ns, ks = cfg["namespace"], range(cfg["n_worlds"])
    ad = load_model("o14")
    tag = f"{mode}_{ns}_{d}_s28"
    sites = [post(1), post(2), post(3)]
    tr = Ctx5(ad, d, "edtrain", range(240), sites)
    te = Ctx5(ad, d, ns, ks, sites)
    info = {"mode": mode, "domain": d, "train": tr.summary(), "test": te.summary()}
    r = len(CLASSES[d]) - 1
    fit_v1 = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    E = {t: fit_v1["editors"][post(t)][r] for t in (1, 2, 3)}
    specs = torch.load(ROOT / f"cache/pilot_v3/stage17/specs_{d}.pt", weights_only=False)["specs"]
    M2 = specs[("post", "M2", 1)]
    assert all(np.allclose(specs[("post", "M2", t)]["left"], M2["left"]) for t in (2, 3))
    cfg2 = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text())
    R = Runner5(te.eng, te.items, te.clean, OUT, tag, te.vocab)
    geo, metas, cost = [], [], []
    trw = tr.items_in(range(192))
    vaw = tr.items_in(range(192, 240))
    for j in (3, 2, 1):
        tb = time.time()
        bases = build_bases(tr, d, j, "v5-s26", lam_rel=E[j]["lam_rel"], cfgs=("G",),
                            families=["B6_path", "B1_clean"], nonfam=("B10_deltapca", "B11_random"))
        info[f"bases_sec_loop{j}"] = time.time() - tb
        for name, b in bases.items():
            metas.append({"loop": j, **basis_meta(name, b, ad.d)})
        U = {"R": bases["B6_path|G"]["U"], "PCA": bases["B10_deltapca|G"]["U"], "rand": bases["B11_random|-"]["U"],
             "clean": bases["B1_clean|G"]["U"]}
        # native low-dim editor and same-rank RRR at loop j (edtrain 0-191 fit, 192-239 val)
        sj = post(j)
        Xtr, Ytr = tr.S[sj][trw], tr.S[sj][tr.part_all[trw]] - tr.S[sj][trw]
        Xva, Yva = tr.S[sj][vaw], tr.S[sj][tr.part_all[vaw]] - tr.S[sj][vaw]
        tl = time.time()
        L48 = lowdim_editor(Xtr, Ytr, Xva, Yva, U["R"][:RANK])
        cost.append({"loop": j, "editor": "L48_lowdim", "params": int(RANK * ad.d + RANK), "fixed_basis_params": RANK * ad.d,
                     "lam_rel": L48["lam_rel"], "val_mse": L48["val_mse"], "fit_sec": time.time() - tl})
        tl = time.time()
        eds, vm = fit_select(Xtr, Xtr + Ytr, Xva, Xva + Yva, [RANK, r])
        RRR48 = eds[RANK]
        cost.append({"loop": j, "editor": "RRR48", "params": int(2 * RANK * ad.d + 2 * ad.d), "fixed_basis_params": 0,
                     "lam_rel": RRR48.lam_rel, "val_mse": vm[RANK], "fit_sec": time.time() - tl})
        cost.append({"loop": j, "editor": f"RRR{r}_refit", "params": int(2 * r * ad.d + 2 * ad.d), "fixed_basis_params": 0,
                     "lam_rel": eds[r].lam_rel, "val_mse": vm[r], "fit_sec": 0.0})
        for (i, jj) in [p for p in DEPLOY + OFFLINE if p[1] == j]:
            P = pair_inputs(te, i, j)
            idx, H, t, s = P["idx"], P["H"], P["t"], P["s"]
            Hi = te.S[post(i)][idx]
            meta = lambda cond, rank=RANK: {"stage": 28, "cond": cond, "src": i, "tgt": j, "site": sj, "rank": rank,  # noqa: E731
                                            "deploy": (i, j) in DEPLOY}
            dn = editor_delta(E[j], H)
            dp = editor_delta(E[i], Hi)
            a = norms(H) / norms(Hi)
            n4 = a[:, None] * dp
            a1 = cfg2["alpha"][f"{d}|post|{j}|{j}|C12p_scalar_pred"]
            pj = {k: BB.proj(n4, v[:RANK]) for k, v in U.items()}
            m2 = apply_spec(M2, H)
            C = {"N0": dn, "N1": a1 * dn, "N2": editor_delta(E[i], H), "N3": dp, "N4": n4,
                 "N5": pj["R"], "N5n": resc(pj["R"], n4), "N4s": resc(n4, pj["R"]),
                 "N6": pj["PCA"], "N6m": resc(pj["PCA"], pj["R"]), "N7": pj["rand"], "N7m": resc(pj["rand"], pj["R"]),
                 "N8": pj["clean"], "N8m": resc(pj["clean"], pj["R"]),
                 "N9": BB.proj(dn, U["R"][:RANK]), "N9n": resc(BB.proj(dn, U["R"][:RANK]), dn),
                 "N10": m2, "N11": BB.proj(m2, U["R"][:RANK]),
                 "L48": lowdim_delta(L48, H), "RRR48": RRR48.delta(H),
                 "O1": s, "O2": BB.proj(s, U["R"][:RANK]), "O3": t}
            for c, D in C.items():
                R.add(meta(c), idx, H, D, t)
            for rk in BB.RANKS:
                if rk == RANK:
                    continue
                for nm, key in (("N5", "R"), ("N6", "PCA"), ("N7", "rand"), ("N8", "clean")):
                    R.add(meta(nm, rk), idx, H, BB.proj(n4, U[key][:rk]), t)
                R.add(meta("O2", rk), idx, H, BB.proj(s, U["R"][:rk]), t)
            # per-item energy / geometry of the predicted update
            g = {"item": idx, "src": i, "tgt": j, "alpha_S3": a, "n_N4": norms(n4), "n_t": norms(t), "n_N0": norms(dn),
                 "cos_N4_t": (n4 * t).sum(1) / (norms(n4) * norms(t))}
            for rk in BB.RANKS:
                for key in U:
                    pr = BB.proj(n4, U[key][:rk])
                    g[f"frac_{key}_r{rk}"] = (pr ** 2).sum(1) / (n4 ** 2).sum(1)
                    if key == "R":
                        g[f"cos_projN4_t_r{rk}"] = (pr * t).sum(1) / np.maximum(norms(pr) * norms(t), 1e-300)
                        g[f"frac_s_R_r{rk}"] = (BB.proj(s, U[key][:rk]) ** 2).sum(1) / (s ** 2).sum(1)
            geo.append(pd.DataFrame(g))
            print(f"  s28 {d} L{i}->L{j}: {len(R.blocks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    R.save()
    pd.concat(geo, ignore_index=True).to_parquet(OUT / f"{tag}_geometry.parquet", compression="zstd")
    pd.DataFrame(metas).to_csv(OUT / f"{tag}_bases.csv", index=False)
    pd.DataFrame(cost).to_csv(OUT / f"{tag}_editors.csv", index=False)
    info.update(n_runs=R.n_runs, inference_sec=R.t_inf, sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                env=env(ad), config_sha256=(cfg or {}).get("sha256_of_content"), rank=RANK,
                n1_alpha={j: cfg2["alpha"][f"{d}|post|{j}|{j}|C12p_scalar_pred"] for j in (1, 2, 3)},
                grad_cache={f"{k[0]}|{k[1]}|{k[2]}": {"n": len(v[0]), "sec": v[2]} for k, v in tr._g.items() if k[0] != "dir"})
    save_json(OUT / f"{tag}_info.json", info)
    print("done", round(time.time() - t0), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
