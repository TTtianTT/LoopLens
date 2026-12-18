"""Pilot v4 Stage 23: readout-relevant subspaces on Ouro-1.4B (post site, T2 codebook, query token).

  v4_jacobian.py smoke   DOMAIN            # confirm3 0-3: VJP vs finite differences, BF16 vs FP32 gradients, cost
  v4_jacobian.py explore DOMAIN [N]        # confirm3 0..N-1 (default 32)
  v4_jacobian.py confirm DOMAIN            # confirm4 0-299 (frozen config verified at start)

Gradients: for each item (source class A, world table codes c_1..c_N), the N-1 margins m_k = L_{c_k} - L_{code(A)}
(c_k != code(A)) are differentiated w.r.t. the target-loop post-norm state at the query token by reverse mode through
the real remaining computation: one forward per batch (items x path points), then one backward per margin index k
(retain_graph) of sum_rows m_{row,k}; rows are independent, so row r of the gradient is dm_{r,k}/dh_r exactly.
R_local = row space at tau = 0; R_path = rows at h + tau t, tau in {0,.25,.5,.75,1} (oracle: uses t), 99% energy;
R_emp = uncentred PCA of training deltas of all ordered class pairs at the target loop (edtrain 0-191), 90%, <= 64;
R_shared = 90% / <= 64 basis of pooled unit R_path rows from independent edtrain worlds 0-31 (no confirm data).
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
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v2.core import build_world_items, code_token_ids  # noqa: E402
from looplens.v3.controls import EPS, cos, iso_dirs, norms, seed_for, unit  # noqa: E402
from looplens.v4.radial import (double_matched, energy_basis, extend_basis, interventions, orthonormal_rows,  # noqa: E402
                                proj_rows, span_basis, split_S)
from looplens.v4.runner import Runner4  # noqa: E402
from v4_codebook import CACHE, OUT, T, Donors, load_items_clean  # noqa: E402

TAUS = [0.0, 0.25, 0.5, 0.75, 1.0]
PAIRS = [(1, 3), (3, 1), (2, 3)]
N_DIRS = {"F1": 2, "F2": 2, "F5": 2, "F1x": 4, "F2x": 4}
N_R1 = 4
CHUNK = 512


def margin_rows(items, idx):
    """Per item: index (into CODES order of cid) of its own code and of the N-1 other table codes (sorted)."""
    from looplens.data.codebook import CODES
    own = np.array([CODES.index(items[i]["code"]) for i in idx])
    oth = np.array([[CODES.index(c) for c in items[i]["table"] if c != items[i]["code"]] for i in idx])
    return own, oth


def grads(ad, items, idx, loop, Hs, cid, bs_rows=160, dtype_check=False):
    """Hs: [n, P, d] states to insert (P path points). Returns G [n, P, N-1, d] float32 and margins [n, P, N-1]."""
    n, P, dim = Hs.shape
    own, oth = margin_rows(items, idx)
    K = oth.shape[1]
    G = np.zeros((n, P, K, dim), np.float32)
    Mg = np.zeros((n, P, K), np.float32)
    cidt = torch.tensor(cid, device=ad.device)
    per = max(1, bs_rows // P)
    for b0 in range(0, n, per):
        bi = np.arange(b0, min(n, b0 + per))
        rows_items = np.repeat(idx[bi], P)
        batch = ad.collate([items[i]["ids"] for i in rows_items])
        R = len(rows_items)
        rows = torch.arange(R, device=ad.device)
        pos = torch.tensor([items[i]["qpos"] for i in rows_items], device=ad.device)
        leaf = torch.as_tensor(Hs[bi].reshape(R, dim), dtype=torch.float32, device=ad.device).clone().requires_grad_(True)
        cnt = {"n": 0}

        def hook(mod, args, out):
            cnt["n"] += 1
            if cnt["n"] != loop:
                return out
            h = out.clone()
            h[rows, pos] = leaf.to(h.dtype)
            return h

        hd = ad.core.norm.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                _, hs, _ = ad.core(input_ids=batch.input_ids.to(ad.device), attention_mask=batch.attention_mask.to(ad.device),
                                   use_cache=False)
                lg = ad.model.lm_head(hs[ad.T - 1][rows, batch.last_pos.to(ad.device)]).float()[:, cidt]
                o = torch.as_tensor(np.repeat(own[bi], P), device=ad.device)
                ot = torch.as_tensor(np.repeat(oth[bi], P, axis=0), device=ad.device)
                m = lg.gather(1, ot) - lg[rows, o][:, None]  # [R, K]
                for k in range(K):
                    (g,) = torch.autograd.grad(m[:, k].sum(), leaf, retain_graph=k < K - 1)
                    G[bi, :, k] = g.float().cpu().numpy().reshape(len(bi), P, dim)
        finally:
            hd.remove()
        assert cnt["n"] == ad.T
        Mg[bi] = m.detach().float().cpu().numpy().reshape(len(bi), P, K)
    return G, Mg, own, oth


def emp_basis(don, d, loop, energy=0.9, kmax=64):
    cls = CLASSES[d]
    s = f"it{loop}_post"
    W = np.arange(don.n_worlds)
    Z = []
    for a in cls:
        for b in cls:
            if a != b:
                Z.append(don.delta(s, W, [a] * len(W), [b] * len(W)))
    Z = np.concatenate(Z)
    _, sv, Vt = np.linalg.svd(Z, full_matrices=False)
    e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    k = min(kmax, int(np.searchsorted(e, energy) + 1))
    return Vt[:k], k, float(e[k - 1])


def shared_basis(ad, cid, d, loop, energy=0.9, kmax=64, worlds=range(32)):
    """R_path rows on independent edtrain worlds (states from the Stage 4 cache), pooled -> SVD basis."""
    don = Donors(d, n_worlds=240)
    items, _ = build_world_items(ad.tok, d, T, "edtrain", list(worlds))
    s = f"it{loop}_post"
    H = don.h(s, [it["k"] for it in items], [it["query"] for it in items])
    idx = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    part = np.array([items[i]["partner"] for i in idx])
    Hs = H[idx][:, None] + np.array(TAUS)[None, :, None] * (H[part] - H[idx])[:, None]
    G, _, _, _ = grads(ad, items, idx, loop, Hs, cid)
    Gr = G.reshape(-1, G.shape[-1]).astype(np.float64)
    Gr /= np.maximum(np.linalg.norm(Gr, axis=1, keepdims=True), 1e-30)
    _, sv, Vt = np.linalg.svd(Gr, full_matrices=False)
    e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    k = min(kmax, int(np.searchsorted(e, energy) + 1))
    return Vt[:k], k, float(e[k - 1]), len(Gr)


def pad_bases(blist, dim):
    kmax = max(1, max(len(b) for b in blist))
    B = np.zeros((len(blist), kmax, dim))
    M = np.zeros((len(blist), kmax))
    for i, b in enumerate(blist):
        B[i, :len(b)] = b
        M[i, :len(b)] = 1
    return B, M


def principal_cos2(A, B):
    """Mean squared cosine of principal angles between row spaces A [ka, d], B [kb, d] (orthonormal rows), normalised by min k."""
    if len(A) == 0 or len(B) == 0:
        return np.nan
    sv = np.linalg.svd(A @ B.T, compute_uv=False)
    return float((sv ** 2).sum() / min(len(A), len(B)))


def main():
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    if mode == "smoke":
        ns, ks = "confirm3", range(4)
    elif mode == "explore":
        ns, ks = "confirm3", range(int(sys.argv[3]) if len(sys.argv) > 3 else 32)
    cfg = None
    if mode == "confirm":
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v4_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage23"]["domains"]
        ns, ks = "confirm4", range(cfg["stage23"]["worlds"][1] + 1)
    pairs = PAIRS if mode != "confirm" else [tuple(p) for p in cfg["stage23"]["pairs"]]
    ad = OuroAdapter()
    for p_ in ad.model.parameters():
        p_.requires_grad_(False)
    cid = code_token_ids(ad.tok)
    items, worlds, clean_logits, S, src = load_items_clean(ad, cid, d, ns, ks)
    valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    part = np.array([items[i]["partner"] for i in valid])
    tag = f"{mode}_{ns}_{d}_s23"
    info = {"mode": mode, "domain": d, "namespace": ns, "n_worlds": len(ks), "clean_source": src, "pairs": pairs,
            "n_dirs": N_DIRS, "taus": TAUS}
    don = Donors(d)
    out_rows = []
    R = Runner4(ad, items, cid, clean_logits, OUT, tag)
    for j in sorted({p[1] for p in pairs}):
        sj = f"it{j}_post"
        Hj, t = S[sj][valid], S[sj][part] - S[sj][valid]
        n, dim = Hj.shape
        ts = time.time()
        Hs = Hj[:, None] + np.array(TAUS)[None, :, None] * t[:, None]
        G, Mg, own, oth = grads(ad, items, valid, j, Hs, cid)
        tg = time.time() - ts
        print(f"  grads loop {j}: {G.shape} {tg:.0f}s", flush=True)
        if mode == "smoke":
            info[f"sec_grads_loop{j}"] = tg
            info[f"n_items_loop{j}"] = n
            np.save(CACHE / f"smoke_s23_G_bf16_{d}_loop{j}.npy", G[:, 0])
        # bases
        Gl = G[:, 0].astype(np.float64)
        Bloc, Bpath = [], []
        rk_loc, k_path = [], []
        for r in range(n):
            b, _, rk = orthonormal_rows(Gl[r], 1e-6)
            Bloc.append(b)
            rk_loc.append(rk)
            bp, kp = energy_basis(G[r].reshape(-1, dim).astype(np.float64), 0.99)
            Bpath.append(bp)
            k_path.append(kp)
        Uemp, kemp, eemp = emp_basis(don, d, j)
        Ush, ksh, esh, nsh = shared_basis(ad, cid, d, j)
        info[f"emp_loop{j}"] = {"k": kemp, "energy": eemp}
        info[f"shared_loop{j}"] = {"k": ksh, "energy": esh, "n_rows": nsh}
        subs = {"local": pad_bases(Bloc, dim), "path": pad_bases(Bpath, dim),
                "emp": (np.broadcast_to(Uemp, (n,) + Uemp.shape), np.ones((n, kemp))),
                "shared": (np.broadcast_to(Ush, (n,) + Ush.shape), np.ones((n, ksh)))}
        # target-margin gradient (k index of the item's target code) for first-order predictions
        from looplens.data.codebook import CODES
        tci = np.array([list(oth[r]).index(CODES.index(items[valid[r]]["target_code"])) for r in range(n)])
        gB = G[np.arange(n), :, tci].astype(np.float64)  # [n, P, d]
        ig = np.trapezoid(np.einsum("npd,nd->np", gB, t), TAUS, axis=1)
        for r in range(n):
            row = {"domain": d, "item": int(valid[r]), "loop": j, "rank_local": rk_loc[r], "k_path": k_path[r],
                   "k_emp": kemp, "k_shared": ksh, "g_t_local": float(gB[r, 0] @ t[r]), "ig_path_t": float(ig[r]),
                   "margin_t0": float(Mg[r, 0, tci[r]]), "margin_t1": float(Mg[r, -1, tci[r]]),
                   "pc_local_path": principal_cos2(Bloc[r], Bpath[r]), "pc_local_emp": principal_cos2(Bloc[r], Uemp),
                   "pc_path_emp": principal_cos2(Bpath[r], Uemp), "pc_path_shared": principal_cos2(Bpath[r], Ush),
                   "pc_local_shared": principal_cos2(Bloc[r], Ush)}
            out_rows.append(row)
        for (i, jj) in [p for p in pairs if p[1] == j]:
            si = f"it{i}_post"
            di = S[si][part] - S[si][valid]
            q1, q2, sin = span_basis(Hj, t)
            ok = (norms(di) > EPS) & (norms(t) > EPS) & (sin > 1e-6)
            nt = norms(t)
            s = nt[:, None] * unit(di)
            p, rr = split_S(s, q1, q2)
            meta = lambda cond, sub: {"stage": 23, "cond": cond, "sub": sub, "src": i, "tgt": j, "group": "post", "site": sj}  # noqa: E731
            sel = np.where(ok)[0]
            R.add(meta("C_nm_src", "-"), valid[sel], Hj[sel], s[sel], t[sel])
            rng = np.random.default_rng(seed_for(ns, d, "s23", i, j, "R1"))
            for k in range(N_R1):
                R.add(meta("R1_iso_dm", "-"), valid[sel], Hj[sel], double_matched(p, norms(rr), iso_dirs(n, dim, rng), q1, q2)[sel],
                      t[sel], k)
            gs = np.einsum("nd,nd->n", gB[:, 0], s)
            for name, (B, M) in subs.items():
                rng = np.random.default_rng(seed_for(ns, d, "s23", i, j, name))
                for c0 in range(0, n, CHUNK):
                    cs_ = slice(c0, min(n, c0 + CHUNK))
                    rows_ = np.arange(n)[cs_]
                    Bc, Mc = np.ascontiguousarray(B[cs_]), M[cs_]
                    Bx, Mx = extend_basis(Bc, Mc, q1[cs_], q2[cs_])
                    F = interventions(s[cs_], t[cs_], Hj[cs_], Bc, Mc, Bx, Mx, q1[cs_], q2[cs_], rng, N_DIRS)
                    s_in, t_in, sx = proj_rows(s[cs_], Bc, Mc), proj_rows(t[cs_], Bc, Mc), proj_rows(s[cs_], Bx, Mx)
                    ss_, tt_ = (s[cs_] ** 2).sum(1), (t[cs_] ** 2).sum(1)
                    cst = np.where(norms(s_in) > 0, cos(s_in, t_in), np.nan)
                    for q, r in enumerate(rows_):
                        out_rows.append({"domain": d, "item": int(valid[r]), "loop": j, "src": i, "sub": name, "kind": "pair",
                                         "frac_s_in": float((s_in[q] ** 2).sum() / ss_[q]), "frac_t_in": float((t_in[q] ** 2).sum() / tt_[q]),
                                         "cos_sin_tin": float(cst[q]), "frac_s_Rprime": float((sx[q] ** 2).sum() / ss_[q]),
                                         "dim": int(Mc[q].sum()), "dim_Rprime": int(Mx[q].sum()), "g_s_local": float(gs[r])})
                    okc = ok[cs_]
                    for fname, lst in F.items():
                        for k, dd in enumerate(lst):
                            R.add(meta(fname, name), valid[rows_[okc]], Hj[cs_][okc], dd[okc], t[cs_][okc], k)
                print(f"  s23 {d} L{i}->L{j} {name}: queued {len(R.blocks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    R.save()
    pd.DataFrame(out_rows).to_parquet(OUT / f"{tag}_subspace.parquet")
    info.update(n_runs=R.n_runs, inference_sec=R.t_inf, sec=time.time() - t0,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=environment_record(ad),
                config_sha256=(cfg or {}).get("sha256_of_content"))
    if mode == "smoke":
        # FP32 reference gradients on the same items (loop 3, tau = 0)
        del ad
        torch.cuda.empty_cache()
        ad32 = OuroAdapter(dtype=torch.float32)
        for p_ in ad32.model.parameters():
            p_.requires_grad_(False)
        for j in sorted({p[1] for p in pairs}):
            Hj = S[f"it{j}_post"][valid]
            G32, _, _, _ = grads(ad32, items, valid, j, Hj[:, None], cid, bs_rows=64)
            Gb = np.load(CACHE / f"smoke_s23_G_bf16_{d}_loop{j}.npy")
            c = np.concatenate([cos(G32[r, 0].astype(np.float64), Gb[r].astype(np.float64)) for r in range(len(valid))])
            info[f"bf16_fp32_grad_cos_loop{j}"] = {"median": float(np.median(c)), "min": float(c.min())}
            # VJP vs central finite differences in FP32
            rng = np.random.default_rng(0)
            v = unit(rng.standard_normal(Hj.shape))
            eps = (1e-3 * norms(Hj))[:, None]
            _, Mp, _, _ = grads(ad32, items, valid, j, (Hj + eps * v)[:, None], cid, bs_rows=64)
            _, Mm, _, _ = grads(ad32, items, valid, j, (Hj - eps * v)[:, None], cid, bs_rows=64)
            fd = (Mp[:, 0] - Mm[:, 0]) / (2 * eps)
            an = np.einsum("nkd,nd->nk", G32[:, 0].astype(np.float64), v)
            info[f"fd_corr_loop{j}"] = float(np.corrcoef(fd.ravel(), an.ravel())[0, 1])
            info[f"fd_relerr_median_loop{j}"] = float(np.median(np.abs(fd - an) / (np.abs(an) + 1e-3)))
            print("  loop", j, "bf16 vs fp32 grad cos", info[f"bf16_fp32_grad_cos_loop{j}"], "FD corr",
                  info[f"fd_corr_loop{j}"], info[f"fd_relerr_median_loop{j}"], flush=True)
        info["peak_mem_gb_fp32"] = torch.cuda.max_memory_allocated() / 1e9
    (OUT / f"{tag}_info.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", round(time.time() - t0), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
