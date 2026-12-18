"""Pilot v2 Stage 11 (GPU): downstream Jacobian of the codebook margin and actual dose-response.

For each item (jacdiag worlds 0-95, T2 codebook, query token, post-norm of loop j):
  m(h) = logit(target code) - logit(source code) at the answer position, as a function of the state h inserted at
  (loop j post-norm, query token); g_j = dm/dh_j by reverse-mode autograd through the REAL remaining computation
  (loops j+1..4 and lm_head; parameters frozen; only the inserted state requires grad, so no prefix graph is kept).
Deltas per ordered pair (i -> j) in {L1->L3, L3->L1, L2->L3}: native d_j(h_j), direct d_i(h_j), source predicted
d_i(h_i), source oracle h_i'-h_i, target oracle h_j'-h_j, source oracle norm-matched to the target oracle, random
direction norm-matched to the target oracle. Dose-response: h_j + a*delta, a in {0,.25,.5,.75,1,1.5,2}.
Checks: finite gradients; identity insertion reproduces clean margins; FP32 vs BF16 gradients/margins; central finite
differences; integrated gradients on a subset (path a: 0 -> 1, 8 midpoints).
Main model copy: FP32 (TF32 off). Outputs: results/pilot_v2/stage11/*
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
from looplens.data.codebook import CODES  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402
from looplens.v2.core import build_world_items, code_token_ids, editor_delta, rownorm  # noqa: E402

OUT = ROOT / "results/pilot_v2/stage11"
PAIRS = [(1, 3), (3, 1), (2, 3)]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
DELTAS = ["native", "direct", "src_pred", "src_oracle", "tgt_oracle", "src_oracle_nm", "random_nm"]


def margin_forward(ad, items, idx, loop, H, tcode, scode, cid, grad=False, bs=None):
    """Insert states H [n, d] at (loop post-norm, qpos) of items idx; returns margins [n], table logits [n, 23]
    and (if grad) dm/dH [n, d]."""
    bs = bs or (48 if grad else 128)
    n = len(idx)
    M = np.zeros(n)
    LG = np.zeros((n, len(cid)), np.float32)
    G = np.zeros((n, ad.d)) if grad else None
    cidt = torch.tensor(cid, device=ad.device)
    for b0 in range(0, n, bs):
        bi = idx[b0:b0 + bs]
        batch = ad.collate([items[i]["ids"] for i in bi])
        rows = torch.arange(len(bi), device=ad.device)
        pos = torch.tensor([items[i]["qpos"] for i in bi], device=ad.device)
        leaf = torch.as_tensor(H[b0:b0 + bs], dtype=torch.float32, device=ad.device).clone().requires_grad_(grad)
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
            with torch.set_grad_enabled(grad):
                out, hs, _ = ad.core(input_ids=batch.input_ids.to(ad.device), attention_mask=batch.attention_mask.to(ad.device),
                                     use_cache=False)
                last = batch.last_pos.to(ad.device)
                lg = ad.model.lm_head(hs[ad.T - 1][rows, last]).float()
                t = torch.as_tensor(tcode[b0:b0 + bs], device=ad.device)
                s = torch.as_tensor(scode[b0:b0 + bs], device=ad.device)
                m = lg[rows, t] - lg[rows, s]
                if grad:
                    (g,) = torch.autograd.grad(m.sum(), leaf)
                    G[b0:b0 + len(bi)] = g.double().cpu().numpy()
        finally:
            hd.remove()
        assert cnt["n"] == ad.T
        M[b0:b0 + len(bi)] = m.detach().double().cpu().numpy()
        LG[b0:b0 + len(bi)] = lg[:, cidt].detach().cpu().numpy()
    return M, LG, G


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter(dtype=torch.float32)
    cid = code_token_ids(ad.tok)
    info = {"env": environment_record(ad), "dtype": "float32"}
    recs, checks = [], []
    for d in sys.argv[1:] or ["weekday", "month"]:
        C = len(CLASSES[d])
        fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
        items, _ = build_world_items(ad.tok, d, "T2", "jacdiag", range(96))
        valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
        part = np.array([items[i]["partner"] for i in valid])
        tok_of = {c: cid[CODES.index(c)] for c in CODES}
        tcode = np.array([tok_of[items[i]["target_code"]] for i in valid])
        scode = np.array([tok_of[items[i]["code"]] for i in valid])
        tabidx = [np.array([CODES.index(c) for c in items[i]["table"]]) for i in valid]
        tpos = np.array([items[i]["table"].index(items[i]["target_code"]) for i in valid])
        # clean states at loops 1-3 post-norm (FP32 forward) via identity insertion of captured states
        from looplens.v2.core import run_arrays
        n = len(items)
        sites = ["it1_post", "it2_post", "it3_post"]
        cl32, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=sites,
                                capture_pos=np.array([[it["qpos"]] for it in items]), batch_size=128)
        S = {int(s[2]): caps[s][:, 0].astype(np.float64) for s in sites}
        # identity-insertion consistency + clean margins
        m_clean = {}
        for j in (1, 3):
            M0, _, _ = margin_forward(ad, items, valid, j, S[j][valid], tcode, scode, cid)
            ref = np.array([cl32[i][CODES.index(items[i]["target_code"])] - cl32[i][CODES.index(items[i]["code"])] for i in valid])
            m_clean[j] = M0
            checks.append(dict(domain=d, check=f"identity_insertion_loop{j}_max_abs_margin_diff", value=float(np.abs(M0 - ref).max())))
        # gradients at the target loops (j = 1, 3)
        Gs = {}
        for j in (1, 3):
            M, _, G = margin_forward(ad, items, valid, j, S[j][valid], tcode, scode, cid, grad=True)
            Gs[j] = G
            checks.append(dict(domain=d, check=f"grad_finite_loop{j}", value=float(np.isfinite(G).all())))
            checks.append(dict(domain=d, check=f"grad_vs_forward_margin_maxdiff_loop{j}", value=float(np.abs(M - m_clean[j]).max())))
        print(d, "grads", f"{time.time() - t0:.0f}s", flush=True)
        rng = np.random.default_rng(11)
        for (i, j) in PAIRS:
            Hi, Hip, Hj, Hjp = S[i][valid], S[i][part], S[j][valid], S[j][part]
            Ei, Ej = fit["editors"][f"it{i}_post"][C - 1], fit["editors"][f"it{j}_post"][C - 1]
            dto = Hjp - Hj
            dso = Hip - Hi
            u = rng.normal(size=Hj.shape); u /= rownorm(u)[:, None]
            D = {"native": editor_delta(Ej, Hj), "direct": editor_delta(Ei, Hj), "src_pred": editor_delta(Ei, Hi),
                 "src_oracle": dso, "tgt_oracle": dto, "src_oracle_nm": dso * (rownorm(dto) / rownorm(dso))[:, None],
                 "random_nm": u * rownorm(dto)[:, None]}
            g = Gs[j]
            for dn, dl in D.items():
                gd = (g * dl).sum(1)
                base = dict(domain=d, src_loop=i, tgt_loop=j, delta=dn)
                for a in ALPHAS:
                    if a == 0:
                        M, LG = m_clean[j], None
                    else:
                        M, LG, _ = margin_forward(ad, items, valid, j, Hj + a * dl, tcode, scode, cid)
                    succ = (np.array([LG[k][tabidx[k]].argmax() for k in range(len(valid))]) == tpos) if LG is not None else np.zeros(len(valid), bool)
                    for k in range(len(valid)):
                        recs.append(dict(base, world=items[valid[k]]["world_id"], query=items[valid[k]]["query"], alpha=a,
                                         g_norm=float(np.linalg.norm(g[k])), delta_norm=float(np.linalg.norm(dl[k])),
                                         g_dot_delta=float(gd[k]), cos_g_delta=float(gd[k] / (np.linalg.norm(g[k]) * np.linalg.norm(dl[k]) + 1e-12)),
                                         m0=float(m_clean[j][k]), m_alpha=float(M[k]), dm_actual=float(M[k] - m_clean[j][k]),
                                         dm_pred=float(a * gd[k]), success=bool(succ[k])))
            # integrated gradients (worlds 0-15) for alpha = 1
            sub = np.array([k for k in range(len(valid)) if items[valid[k]]["k"] < 16])
            for dn, dl in D.items():
                ig = np.zeros(len(sub))
                for step in range(8):
                    a = (step + 0.5) / 8
                    _, _, Gp = margin_forward(ad, items, valid[sub], j, Hj[sub] + a * dl[sub], tcode[sub], scode[sub], cid, grad=True)
                    ig += (Gp * dl[sub]).sum(1) / 8
                for kk, k in enumerate(sub):
                    recs.append(dict(domain=d, src_loop=i, tgt_loop=j, delta=dn, world=items[valid[k]]["world_id"],
                                     query=items[valid[k]]["query"], alpha=-1.0, ig_pred=float(ig[kk])))
            print(d, i, j, f"{time.time() - t0:.0f}s", flush=True)
        # finite differences (central) on 32 items for the target-oracle and native directions, loop 3
        sub = np.arange(min(32, len(valid)))
        for dn in ("tgt_oracle", "native", "random_nm"):
            dl = {"tgt_oracle": S[3][part] - S[3][valid], "native": editor_delta(fit["editors"]["it3_post"][C - 1], S[3][valid]),
                  "random_nm": None}[dn]
            if dl is None:
                dl = np.random.default_rng(5).normal(size=S[3][valid].shape)
            uvec = dl[sub] / rownorm(dl[sub])[:, None]
            for eps in (0.05, 0.5, 2.0):
                mp, _, _ = margin_forward(ad, items, valid[sub], 3, S[3][valid][sub] + eps * uvec, tcode[sub], scode[sub], cid)
                mm, _, _ = margin_forward(ad, items, valid[sub], 3, S[3][valid][sub] - eps * uvec, tcode[sub], scode[sub], cid)
                fd = (mp - mm) / (2 * eps)
                an = (Gs[3][sub] * uvec).sum(1)
                checks.append(dict(domain=d, check=f"finite_diff_{dn}_eps{eps}_corr", value=float(np.corrcoef(fd, an)[0, 1])))
                checks.append(dict(domain=d, check=f"finite_diff_{dn}_eps{eps}_median_rel_err",
                                   value=float(np.median(np.abs(fd - an) / (np.abs(an) + 1e-6)))))
        # precision: BF16 model gradient vs FP32 gradient (loop 3, 32 items)
        if d == (sys.argv[1:] or ["weekday"])[0]:
            ad16 = OuroAdapter(dtype=torch.bfloat16)
            M16, _, G16 = margin_forward(ad16, items, valid[sub], 3, S[3][valid][sub], tcode[sub], scode[sub], cid, grad=True)
            cos = (G16 * Gs[3][sub]).sum(1) / (rownorm(G16) * rownorm(Gs[3][sub]))
            checks.append(dict(domain=d, check="bf16_vs_fp32_grad_cos_mean", value=float(cos.mean())))
            checks.append(dict(domain=d, check="bf16_vs_fp32_grad_cos_min", value=float(cos.min())))
            checks.append(dict(domain=d, check="bf16_vs_fp32_margin_max_abs_diff", value=float(np.abs(M16 - m_clean[3][sub]).max())))
            checks.append(dict(domain=d, check="bf16_vs_fp32_gradnorm_ratio_median", value=float(np.median(rownorm(G16) / rownorm(Gs[3][sub])))))
            del ad16
            torch.cuda.empty_cache()
        pd.DataFrame(recs).to_parquet(OUT / "jacobian_persample.parquet")
        pd.DataFrame(checks).to_csv(OUT / "jacobian_checks.csv", index=False)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                note="gradient clipping is not used anywhere: torch.autograd.grad returns raw gradients")
    (OUT / "info.json").write_text(json.dumps(info, indent=1, default=str))
    print(pd.DataFrame(checks).to_string())


if __name__ == "__main__":
    main()
