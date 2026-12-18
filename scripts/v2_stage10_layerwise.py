"""Pilot v2 Stage 10 (GPU): layerwise dynamics over all 4 x 24 unrolled positions.

Corpora (fixed, reproducible): WikiText align-val documents (v1 Stage-6 corpus, 300 docs x 16 tokens),
Stage-1 explicit sentences (train+val splits) for weekday / month / symbol at P1 (class word) and P2
(fixed neutral suffix token). States are kept on the GPU; only summary statistics are written.

Notation: X[t][0] = input of loop t (embedding for t=1, post-norm of loop t-1 otherwise), X[t][l] = output of
decoder layer l (l = 1..24; l = 24 is PRE-norm), P[t] = post-norm of loop t. Block update D[t][l] = X[t][l] - X[t][l-1].
The loop-boundary RMSNorm (X[t][24] -> P[t]) is reported separately ('boundary' rows) and is never mixed into
block updates.
Controls: raw | centred (per-site mean removed) | RMS-normalised rows | unit-norm updates (matched update norms)
| pre-norm vs post-norm.
Output: results/pilot_v2/stage10/layerwise_dynamics.csv (long format)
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
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402

OUT = ROOT / "results/pilot_v2/stage10"
PAIRS = [(1, 2), (2, 3), (3, 4), (1, 3), (1, 4), (2, 4)]


@torch.no_grad()
def capture_all(ad, ids_list, pos_list, bs=64):
    """Returns GPU tensor S [T, L+1, N, d] (index 0 = loop input) and P [T, N, d] (post-norm), float32."""
    T, L, d = ad.T, ad.L, ad.d
    N = sum(len(p) for p in pos_list)
    S = torch.zeros(T, L + 1, N, d, device=ad.device)
    Pn = torch.zeros(T, N, d, device=ad.device)
    cnt = {}
    cur = {}

    def mk(key):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            cnt[key] = cnt.get(key, 0) + 1
            t = cnt[key]
            g = h[cur["rows"], cur["pos"]].float()
            if key == "post":
                Pn[t - 1, cur["sl"]] = g
                if t < T:
                    S[t, 0, cur["sl"]] = g
            else:
                S[t - 1, key, cur["sl"]] = g
        return hook

    hs = [layer.register_forward_hook(mk(l + 1)) for l, layer in enumerate(ad.core.layers)]
    hs.append(ad.core.norm.register_forward_hook(mk("post")))
    E = ad.core.embed_tokens.weight
    n0 = 0
    try:
        for b0 in range(0, len(ids_list), bs):
            ids = ids_list[b0:b0 + bs]
            ps = pos_list[b0:b0 + bs]
            batch = ad.collate(ids)
            rows = torch.tensor([r for r, p in enumerate(ps) for _ in p], device=ad.device)
            pos = torch.tensor([x for p in ps for x in p], device=ad.device)
            n = len(pos)
            cur.update(rows=rows, pos=pos, sl=slice(n0, n0 + n))
            cnt.clear()
            ad.core(input_ids=batch.input_ids.to(ad.device), attention_mask=batch.attention_mask.to(ad.device), use_cache=False)
            assert all(v == T for v in cnt.values()) and len(cnt) == L + 1, cnt
            S[0, 0, n0:n0 + n] = E[batch.input_ids.to(ad.device)[rows, pos]].float()
            n0 += n
    finally:
        for h in hs:
            h.remove()
    return S, Pn


def eff_rank(X):
    s = torch.linalg.svdvals(X.float()).double()
    p = s ** 2 / (s ** 2).sum()
    ent = -(p[p > 0] * p[p > 0].log()).sum()
    return float(ent.exp()), float(p[0])


def ctr(X):
    return X - X.mean(0, keepdim=True)


def rmsn(X):
    return X / X.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)


def unit(X):
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)


def mcos(A, B):
    return float(((A * B).sum(1) / (A.norm(dim=1) * B.norm(dim=1)).clamp_min(1e-12)).mean())


def cka(A, B):
    A, B = ctr(A).float(), ctr(B).float()
    return float((A.T @ B).norm() ** 2 / ((A.T @ A).norm() * (B.T @ B).norm()))


def subspace(X, k):
    U, s, Vh = torch.linalg.svd(ctr(X).float(), full_matrices=False)
    return Vh[:k].T


def mean_angle(Qa, Qb):
    s = torch.linalg.svdvals(Qa.T @ Qb).clamp(-1, 1)
    return float(torch.rad2deg(torch.arccos(s)).mean())


def metrics(S, Pn, corpus, position, labels=None, pair_idx=None, C=None):
    T, L1 = S.shape[0], S.shape[1]
    rows = []
    add = lambda **k: rows.append(dict(corpus=corpus, position=position, **k))
    for t in range(T):
        for l in range(L1):
            X = S[t, l]
            er, top = eff_rank(ctr(X))
            er_r, top_r = eff_rank(ctr(rmsn(X)))
            add(metric="state_norm", t=t + 1, t2=0, layer=l, value=float(X.norm(dim=1).mean()))
            add(metric="state_effrank_ctr", t=t + 1, t2=0, layer=l, value=er)
            add(metric="state_top1energy_ctr", t=t + 1, t2=0, layer=l, value=top)
            add(metric="state_effrank_rms_ctr", t=t + 1, t2=0, layer=l, value=er_r)
            add(metric="state_top1energy_rms_ctr", t=t + 1, t2=0, layer=l, value=top_r)
            if l >= 1:
                D = X - S[t, l - 1]
                add(metric="upd_norm", t=t + 1, t2=0, layer=l, value=float(D.norm(dim=1).mean()))
                add(metric="upd_rel", t=t + 1, t2=0, layer=l, value=float((D.norm(dim=1) / S[t, l - 1].norm(dim=1).clamp_min(1e-8)).mean()))
                add(metric="cos_in_out", t=t + 1, t2=0, layer=l, value=mcos(S[t, l - 1], X))
                eu, tu = eff_rank(ctr(D))
                eu1, tu1 = eff_rank(ctr(unit(D)))
                add(metric="upd_effrank_ctr", t=t + 1, t2=0, layer=l, value=eu)
                add(metric="upd_top1energy_ctr", t=t + 1, t2=0, layer=l, value=tu)
                add(metric="upd_effrank_unit_ctr", t=t + 1, t2=0, layer=l, value=eu1)
                add(metric="upd_top1energy_unit_ctr", t=t + 1, t2=0, layer=l, value=tu1)
        # loop boundary (RMSNorm): pre = X[t][24], post = P[t]
        pre, post = S[t, L1 - 1], Pn[t]
        add(metric="boundary_norm_pre", t=t + 1, t2=0, layer=L1 - 1, value=float(pre.norm(dim=1).mean()))
        add(metric="boundary_norm_post", t=t + 1, t2=0, layer=L1 - 1, value=float(post.norm(dim=1).mean()))
        add(metric="boundary_cos_pre_post", t=t + 1, t2=0, layer=L1 - 1, value=mcos(pre, post))
        add(metric="boundary_cos_pre_post_ctr", t=t + 1, t2=0, layer=L1 - 1, value=mcos(ctr(pre), ctr(post)))
    for (a, b) in PAIRS:
        for l in range(L1):
            Xa, Xb = S[a - 1, l], S[b - 1, l]
            add(metric="state_cos_raw", t=a, t2=b, layer=l, value=mcos(Xa, Xb))
            add(metric="state_cos_ctr", t=a, t2=b, layer=l, value=mcos(ctr(Xa), ctr(Xb)))
            add(metric="state_cos_rms_ctr", t=a, t2=b, layer=l, value=mcos(ctr(rmsn(Xa)), ctr(rmsn(Xb))))
            add(metric="state_cka", t=a, t2=b, layer=l, value=cka(Xa, Xb))
            if l >= 1:
                Da, Db = Xa - S[a - 1, l - 1], Xb - S[b - 1, l - 1]
                add(metric="upd_cos_raw", t=a, t2=b, layer=l, value=mcos(Da, Db))
                add(metric="upd_cos_ctr", t=a, t2=b, layer=l, value=mcos(ctr(Da), ctr(Db)))
                add(metric="upd_cos_unit_ctr", t=a, t2=b, layer=l, value=mcos(ctr(unit(Da)), ctr(unit(Db))))
                add(metric="upd_cka", t=a, t2=b, layer=l, value=cka(Da, Db))
            if labels is not None:
                lab = torch.as_tensor(labels, device=S.device)
                cen = lambda X: torch.stack([X[lab == c].mean(0) for c in range(C)])
                qa, qb = subspace(cen(Xa), C - 1), subspace(cen(Xb), C - 1)
                add(metric="class_center_angle", t=a, t2=b, layer=l, value=mean_angle(qa, qb))
                ia, ib = torch.as_tensor(pair_idx[0], device=S.device), torch.as_tensor(pair_idx[1], device=S.device)
                da, db = Xa[ib] - Xa[ia], Xb[ib] - Xb[ia]
                qa, qb = subspace(da, C - 1), subspace(db, C - 1)
                add(metric="cf_delta_angle", t=a, t2=b, layer=l, value=mean_angle(qa, qb))
                add(metric="cf_delta_cos", t=a, t2=b, layer=l, value=mcos(da, db))
                if l == L1 - 1:  # same for post-norm states
                    Pa, Pb = Pn[a - 1], Pn[b - 1]
                    qa, qb = subspace(cen(Pa), C - 1), subspace(cen(Pb), C - 1)
                    add(metric="class_center_angle_postnorm", t=a, t2=b, layer=l, value=mean_angle(qa, qb))
                    qa, qb = subspace(Pa[ib] - Pa[ia], C - 1), subspace(Pb[ib] - Pb[ia], C - 1)
                    add(metric="cf_delta_angle_postnorm", t=a, t2=b, layer=l, value=mean_angle(qa, qb))
    return rows


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter()
    rows = []
    wk = [json.loads(l) for l in open(ROOT / "data/stage6/wikitext_align.jsonl")]
    wk = [r for r in wk if r["split"] == "align_val"]
    S, Pn = capture_all(ad, [r["ids"] for r in wk], [r["positions"] for r in wk])
    rows += metrics(S, Pn, "wikitext", "16 sampled tokens/doc")
    pd.DataFrame(rows).to_csv(OUT / "layerwise_dynamics.partial.csv", index=False)
    print("wikitext", S.shape, f"{time.time() - t0:.0f}s", flush=True)
    del S, Pn
    info = {"wikitext_tokens": sum(len(r["positions"]) for r in wk)}
    for d in ["weekday", "month", "symbol"]:
        rs = [json.loads(l) for l in open(ROOT / f"data/stage1/{d}.jsonl")]
        rs = [r for r in rs if r["kind"] == "explicit" and r["split"] in ("train", "val")]
        idx = {r["sample_id"]: i for i, r in enumerate(rs)}
        pairs = [(i, idx[r["paired_example_id"]]) for i, r in enumerate(rs) if r["paired_example_id"] in idx]
        ids = [ad.tok.encode(r["source_text"]) for r in rs]
        assert all(i_[r["p1"]] == i_[r["p1"]] for i_, r in zip(ids, rs))
        for pk in ("p1", "p2"):
            S, Pn = capture_all(ad, ids, [[r[pk]] for r in rs])
            rows += metrics(S, Pn, d, pk.upper(), labels=[r["label_idx"] for r in rs],
                            pair_idx=(np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])), C=len(CLASSES[d]))
            print(d, pk, S.shape, f"{time.time() - t0:.0f}s", flush=True)
            del S, Pn
        info[d] = {"n_sentences": len(rs), "n_pairs": len(pairs)}
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "layerwise_dynamics.csv", index=False)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=environment_record(ad))
    (OUT / "info.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", info["sec"])


if __name__ == "__main__":
    main()
