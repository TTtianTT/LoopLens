"""Pilot v5 Stage 30: can the fixed functional subspace suppress irrelevant perturbations? (Ouro-1.4B, post, L1 -> L3)

  v5_s30.py smoke|explore|confirm DOMAIN

Fixed basis R = B6 path basis (G configuration, edtrain), rank 48, target loop 3. Inputs x: 'sem' = s (norm-matched
source oracle C) and 'pred' = N4 (S3 transplant of the frozen v1 loop-1 editor). Perturbation e with |e| = beta |x|:
  A iso       isotropic Gaussian                      B cov     Gaussian with the training delta covariance (loop 3)
  C inR       random direction inside R               D outR    random direction orthogonal to R
  E wrongcls  transplanted loop-1 delta toward a wrong class of the same world (h_1(C) - h_1(A), C not succ A)
  F wrongdom  a loop-3 training delta of another domain (edtrain, random ordered class pair)
  G editres   residual between two independently fitted loop-1 editors (edtrain worlds 0-95 vs 96-191), S3-transplanted
  H lowq      error of a low-quality loop-1 editor (8 edtrain worlds) relative to the v1 editor, S3-transplanted
(G and H: editors fitted on edtrain train worlds; lam on edtrain 192-239.)
beta in {0, .1, .25, .5, 1, 2}. Methods on y = x + e: corrupt (y), FP P_R y, PCA P_PCA y (B10), RAND P_rand y (B11),
SHRINK (|P_R y| / |y|) y, FPn = P_R y rescaled to |y|, PCAm / RANDm = P_PCA y / P_rand y rescaled to |P_R y|.
Gaussian noise suppression by projection is expected linear algebra; the method claim rests on E-H only.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import OUT, ROOT, Ctx5, all_pairs_deltas, build_bases, env, load_model, pair_inputs, post, save_json  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import fit_select  # noqa: E402
from looplens.v2.core import editor_delta  # noqa: E402
from looplens.v3.controls import norms, seed_for, unit  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

PAIR = (1, 3)
BETAS = [0.1, 0.25, 0.5, 1.0, 2.0]
RANK = 48
TYPES = ["A_iso", "B_cov", "C_inR", "D_outR", "E_wrongcls", "F_wrongdom", "G_editres", "H_lowq"]
OTHER = {"weekday": "month", "month": "weekday"}


def main():
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    cfg = None
    if mode == "smoke":
        ns, ks = "confirm4", range(4)
    elif mode == "explore":
        ns, ks = "confirm4", range(48)
    else:
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage30"]["domains"]
        ns, ks = cfg["namespace"], range(cfg["n_worlds"])
    i, j = PAIR
    ad = load_model("o14")
    tag = f"{mode}_{ns}_{d}_s30"
    sites = [post(1), post(3)]
    tr = Ctx5(ad, d, "edtrain", range(240), sites)
    N = len(CLASSES[d])
    fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    bases = build_bases(tr, d, j, "v5-s26", cfgs=("G",), families=["B6_path"], nonfam=("B10_deltapca", "B11_random"))
    U = {"R": bases["B6_path|G"]["U"][:RANK], "PCA": bases["B10_deltapca|G"]["U"][:RANK], "rand": bases["B11_random|-"]["U"][:RANK]}
    Dz = all_pairs_deltas(tr, range(150), post(j))
    cf = BB.delta_pca(Dz, kmax=256)
    covf = (cf["sv"][:256, None] / np.sqrt(len(Dz))) * cf["U"]
    # independent / low-quality loop-1 editors (edtrain train worlds; lam on 192-239)
    si = post(i)
    va = tr.items_in(range(192, 240))

    def fit_on(worlds):
        ii = tr.items_in(worlds)
        eds, _ = fit_select(tr.S[si][ii], tr.S[si][tr.part_all[ii]], tr.S[si][va], tr.S[si][tr.part_all[va]], [N - 1])
        return eds[N - 1]
    Ea, Eb, Ew = fit_on(range(96)), fit_on(range(96, 192)), fit_on(range(8))
    del tr
    torch.cuda.empty_cache()
    trO = Ctx5(ad, OTHER[d], "edtrain", range(150), [post(j)])
    DO = all_pairs_deltas(trO, range(150), post(j))
    del trO
    torch.cuda.empty_cache()
    te = Ctx5(ad, d, ns, ks, sites)
    P = pair_inputs(te, i, j)
    idx, H, t, s = P["idx"], P["H"], P["t"], P["s"]
    n, dim = s.shape
    Hi = te.S[si][idx]
    a = norms(H) / norms(Hi)
    n4 = a[:, None] * editor_delta(fit["editors"][si][N - 1], Hi)
    rng = np.random.default_rng(seed_for(ns, d, "s30", "dirs"))
    # wrong-class source deltas (same test world, class not in {A, succ A})
    alt = []
    for ii in idx:
        it = te.items[ii]
        ch = [c for c in CLASSES[d] if (it["k"], c) in te.key and c not in (it["query"], it["target"])]
        alt.append(te.key[(it["k"], ch[rng.integers(len(ch))])])
    dirs = {"A_iso": rng.standard_normal((n, dim)),
            "B_cov": rng.standard_normal((n, covf.shape[0])) @ covf,
            "C_inR": BB.proj(rng.standard_normal((n, dim)), U["R"]),
            "D_outR": BB.perp(rng.standard_normal((n, dim)), U["R"]),
            "E_wrongcls": te.S[si][np.array(alt)] - Hi,
            "F_wrongdom": DO[rng.integers(len(DO), size=n)],
            "G_editres": a[:, None] * (Eb.delta(Hi) - Ea.delta(Hi)),
            "H_lowq": a[:, None] * (Ew.delta(Hi) - editor_delta(fit["editors"][si][N - 1], Hi))}
    dirs = {k: unit(v) for k, v in dirs.items()}
    R = Runner5(te.eng, te.items, te.clean, OUT, tag, te.vocab)
    geo = []
    meta = lambda inp, typ, beta, method: {"stage": 30, "input": inp, "type": typ, "beta": beta, "cond": method,  # noqa: E731
                                           "src": i, "tgt": j, "site": post(j)}
    for inp, x in (("sem", s), ("pred", n4)):
        for typ in TYPES:
            for beta in ([0.0] if typ == TYPES[0] else []) + BETAS:
                y = x + beta * norms(x)[:, None] * dirs[typ]
                pR, pP, pX = BB.proj(y, U["R"]), BB.proj(y, U["PCA"]), BB.proj(y, U["rand"])
                M = {"corrupt": y, "FP": pR, "PCA": pP, "RAND": pX, "SHRINK": (norms(pR) / norms(y))[:, None] * y,
                     "FPn": norms(y)[:, None] * unit(pR), "PCAm": norms(pR)[:, None] * unit(pP), "RANDm": norms(pR)[:, None] * unit(pX)}
                tt = typ if beta > 0 else "none"
                for mth, D in M.items():
                    R.add(meta(inp, tt, beta, mth), idx, H, D, t)
                e = y - x
                geo.append({"input": inp, "type": tt, "beta": beta, "frac_e_inR": float(np.median((BB.proj(e, U["R"]) ** 2).sum(1) / np.maximum((e ** 2).sum(1), 1e-300))) if beta > 0 else np.nan,
                            "frac_x_inR": float(np.median((BB.proj(x, U["R"]) ** 2).sum(1) / (x ** 2).sum(1))),
                            "cos_e_x": float(np.median((e * x).sum(1) / np.maximum(norms(e) * norms(x), 1e-300))) if beta > 0 else np.nan})
        print(f"  s30 {d} {inp}: {len(R.blocks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    R.save()
    pd.DataFrame(geo).to_csv(OUT / f"{tag}_geometry.csv", index=False)
    info = {"mode": mode, "domain": d, "test": te.summary(), "n_runs": R.n_runs, "inference_sec": R.t_inf, "sec": time.time() - t0,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "env": env(ad), "config_sha256": (cfg or {}).get("sha256_of_content"),
            "editor_lam": {"a": Ea.lam_rel, "b": Eb.lam_rel, "weak": Ew.lam_rel}}
    save_json(OUT / f"{tag}_info.json", info)
    print("done", round(time.time() - t0), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
