"""Stage 0: model anatomy and intervention-correctness audit for Ouro-1.4B (GPU).

Writes results/pilot_v1/stage0/audit.json (consumed by scripts/write_model_audit.py).
Tests A-I run here on the real model; test J (toy network) is tests/test_toy_hooks.py.
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.models.loop_hooks import Capture, Intervention, site_name  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402

OUT = ROOT / "results/pilot_v1/stage0"
OUT.mkdir(parents=True, exist_ok=True)

PROMPTS = [
    "The meeting is scheduled for Monday, as noted in the log.",
    "Today is Sunday. Tomorrow is",
    "The month after March is",
    "Monday = K\nTuesday = R\nWednesday = P\nThe selected day is Tuesday. The corresponding code is",
    "Seven plus five equals",
    "In the quiet village by the river, the old baker opened his shop every morning before sunrise and",
    "x",
    "The capital of France is",
]


def cmp(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return {
        "max_abs": float(d.max()),
        "rel_l2": float((a - b).norm() / b.norm().clamp_min(1e-12)),
        "top1_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
    }


def main():
    t0 = time.time()
    ad = OuroAdapter()
    res = {"env": environment_record(ad), "config": ad.model.config.to_dict()}
    tok = ad.tok
    res["tokenizer"] = {"class": type(tok).__name__, "bos": tok.bos_token, "bos_id": tok.bos_token_id,
                        "eos": tok.eos_token, "eos_id": tok.eos_token_id, "pad": tok.pad_token,
                        "adds_bos": tok.encode("Hello")[0] == tok.bos_token_id,
                        "padding_policy": "right padding with eos id, attention_mask=0, positions 0..n-1"}
    res["module_structure"] = {
        "n_layers_modulelist": len(ad.core.layers), "total_ut_steps": ad.T,
        "decoder_layer_children": [n for n, _ in ad.core.layers[0].named_children()],
        "core_children": [n for n, _ in ad.core.named_children()],
        "early_exit_gate": str(ad.core.early_exit_gate),
        "lm_head": str(ad.model.lm_head),
        "n_params": sum(p.numel() for p in ad.model.parameters()),
    }

    batch = ad.encode(PROMPTS)
    ids, am = batch.input_ids.cuda(), batch.attention_mask.cuda()
    B = len(PROMPTS)
    ar = torch.arange(B)
    lp = batch.last_pos

    # ---------------- A: official forward vs instrumented (no-op) forward -------------
    with torch.no_grad():
        off = ad.model(input_ids=ids, attention_mask=am, use_cache=False, exit_at_step=ad.T - 1,
                       use_weighted_exit=False).logits.float().cpu()
    ins = ad.forward(batch, full_logits=True)
    ref_logits, _ = ad.reference_forward(batch)
    valid = batch.attention_mask.bool()
    res["A_official_vs_instrumented"] = cmp(ins["logits_full"][valid], off[valid])
    res["A_official_vs_reference_loop"] = cmp(ref_logits[valid], off[valid])
    res["A_hook_counts"] = ins["counts"]

    # ---------------- E: hook site identity vs reference loop + call order -----------
    sites = [(t, s) for t in range(1, ad.T + 1) for s in (6, 12, 18, 24, "post")]
    pos_all = torch.stack([torch.arange(batch.input_ids.shape[1])] * B)
    pos_all = torch.where(batch.attention_mask.bool(), pos_all, torch.full_like(pos_all, -1))
    cap = Capture(sites, pos_all)
    ad.forward(batch, capture=cap)
    _, rec = ad.reference_forward(batch, record_sites=sites)
    e = {}
    for s in sites:
        got = cap.out[site_name(s)][valid]
        exp = rec[s][valid]
        e[site_name(s)] = float((got - exp).abs().max())
    res["E_capture_vs_reference_maxabs"] = e
    res["E_trace_order_ok"] = ad.hooks.trace == [(t, s) for t in range(1, 5) for s in list(range(1, 25)) + ["post"]]
    # pre-norm vs post-norm distinction (loop 4): post-norm feeds lm_head
    pre = cap.out["it4_L24"][valid]
    post = cap.out["it4_post"][valid]
    res["E_prenorm_vs_postnorm"] = {
        "it4_L24_norm_mean": float(pre.norm(dim=-1).mean()), "it4_post_norm_mean": float(post.norm(dim=-1).mean()),
        "max_abs_diff": float((pre - post).abs().max()),
        "lm_head_on_post_equals_logits_maxabs": float(
            (ad.model.lm_head(cap.out["it4_post"].cuda().to(ad.dtype)).float().cpu()[valid] - off[valid]).abs().max()),
    }
    norms = {}
    for s in sites:
        x = cap.out[site_name(s)][valid]
        norms[site_name(s)] = float(x.norm(dim=-1).median())
    res["E_state_norm_median_by_site"] = norms

    # ---------------- B/C: identity & zero-delta interventions ------------------------
    clean_logits = ins["logits"]
    bc = {}
    for s in [(1, "post"), (2, 12), (3, "post"), (4, 24), (4, "post"), (1, 6)]:
        p = torch.clamp(lp - 2, min=0)
        v = cap.out[site_name(s)][ar, p]
        for mode, kw in [("replace", {"value": v}), ("add", {"value": torch.zeros_like(v)}),
                         ("fn", {"fn": lambda z: z.clone()})]:
            o = ad.forward(batch, [Intervention(s, ar, p, mode, **kw)])
            bc[f"{site_name(s)}_{mode}"] = cmp(o["logits"], clean_logits)
    res["BC_identity_zero_delta"] = bc

    # ---------------- D: single vs batched ---------------------------------------------
    single = []
    single_caps = []
    for i, ptxt in enumerate(PROMPTS):
        b1 = ad.encode([ptxt])
        c1 = Capture([(2, "post"), (4, "post")], torch.arange(b1.input_ids.shape[1]).view(1, -1))
        o1 = ad.forward(b1, capture=c1)
        single.append(o1["logits"][0])
        single_caps.append(c1.out)
    single = torch.stack(single)
    res["D_single_vs_batched_logits"] = cmp(single, clean_logits)
    dmax = 0.0
    for i in range(B):
        n = int(batch.lengths[i])
        for k in ("it2_post", "it4_post"):
            dmax = max(dmax, float((single_caps[i][k][0, :n] - cap.out[k][i, :n]).abs().max()))
    res["D_single_vs_batched_state_maxabs"] = dmax

    # D in float32: separates bf16 kernel-shape noise from padding/masking bugs
    ad32 = OuroAdapter(dtype=torch.float32)
    full32 = ad32.forward(batch)["logits"]
    single32 = torch.stack([ad32.forward(ad32.encode([t]))["logits"][0] for t in PROMPTS])
    res["D_fp32_single_vs_batched_logits"] = cmp(single32, full32)
    res["D_bf16_vs_fp32_batched_logits"] = cmp(clean_logits, full32)
    del ad32
    torch.cuda.empty_cache()

    # ---------------- F/H: locality and no contamination --------------------------------
    i0 = 3  # codebook prompt
    p0 = int(lp[i0]) - 6
    delta = torch.randn(1, ad.d) * 20.0
    site = (2, "post")
    capF = Capture(sites, pos_all)
    vbefore = delta.clone()
    oF = ad.forward(batch, [Intervention(site, torch.tensor([i0]), torch.tensor([p0]), "add", value=delta)], capture=capF)
    f = {"other_rows_logits_maxabs": float((oF["logits"][ar != i0] - clean_logits[ar != i0]).abs().max()),
         "edited_row_logit_change_maxabs": float((oF["logits"][i0] - clean_logits[i0]).abs().max()),
         "value_tensor_unchanged": bool(torch.equal(vbefore, delta))}
    order = [(t, s) for t in range(1, 5) for s in (6, 12, 18, 24, "post")]
    before = order[: order.index(site)]
    after = order[order.index(site) + 1:]
    f["sites_before_edit_all_positions_maxabs"] = max(
        float((capF.out[site_name(s)] - cap.out[site_name(s)]).abs().max()) for s in before)
    f["sites_after_edit_positions_lt_p_maxabs"] = max(
        float((capF.out[site_name(s)][i0, :p0] - cap.out[site_name(s)][i0, :p0]).abs().max()) for s in after)
    f["sites_after_edit_positions_ge_p_changed"] = min(
        float((capF.out[site_name(s)][i0, p0:int(batch.lengths[i0])] - cap.out[site_name(s)][i0, p0:int(batch.lengths[i0])]).abs().max())
        for s in after)
    ed = capF.out[site_name(site)][i0, p0] - cap.out[site_name(site)][i0, p0]
    f["edit_site_delta_recovered_rel_err"] = float((ed - delta[0]).norm() / delta[0].norm())
    res["F_locality"] = f
    again = ad.forward(batch)
    res["H_clean_rerun_after_edit"] = cmp(again["logits"], clean_logits)
    # duplicate prompt rows: edit row 0 only
    b2 = ad.encode([PROMPTS[3], PROMPTS[3]])
    o2c = ad.forward(b2)
    o2e = ad.forward(b2, [Intervention((1, "post"), torch.tensor([0]), torch.tensor([p0]), "add", value=delta)])
    res["H_duplicate_rows"] = {"row1_unchanged_maxabs": float((o2e["logits"][1] - o2c["logits"][1]).abs().max()),
                               "row0_changed_maxabs": float((o2e["logits"][0] - o2c["logits"][0]).abs().max())}

    # ---------------- G: hook cleanup ---------------------------------------------------
    g = {"after_runs": ad.hooks.n_registered_hooks()}
    try:
        with ad.hooks.instrument():
            raise RuntimeError("deliberate")
    except RuntimeError:
        pass
    g["after_exception"] = ad.hooks.n_registered_hooks()
    res["G_hooks_registered"] = g

    # ---------------- I: early-exit / logit selection ----------------------------------
    with torch.no_grad():
        dflt = ad.model(input_ids=ids, attention_mask=am, use_cache=False).logits.float().cpu()
        wtd = ad.model(input_ids=ids, attention_mask=am, use_cache=False, exit_threshold=None,
                       use_weighted_exit=True).logits.float().cpu()
        # recompute exit pdf as in modeling_ouro
        out = ad.core(input_ids=ids, attention_mask=am, use_cache=False)
        gates = out[2]
        rem = torch.ones_like(gates[0].squeeze(-1))
        pdf = []
        for k, gt in enumerate(gates):
            lam = torch.sigmoid(gt.squeeze(-1))
            if k < len(gates) - 1:
                pdf.append(lam * rem); rem = rem * (1 - lam)
            else:
                pdf.append(rem)
        pdf = torch.stack(pdf, 2).float().cpu()
        cum = pdf.cumsum(2)
        last_hidden = out[0].last_hidden_state
        lm_last = ad.model.lm_head(last_hidden).float().cpu()
        hs_list = out[1]
        step_logits = [ad.model.lm_head(hh).float().cpu() for hh in hs_list]
    weighted_manual = sum(pdf[..., k:k + 1] * step_logits[k] for k in range(len(step_logits)))
    per_loop_agree = [float((step_logits[k][valid].argmax(-1) == off[valid].argmax(-1)).float().mean())
                      for k in range(len(step_logits))]
    exit_step_thr1 = torch.where((cum >= 1.0).any(2), (cum >= 1.0).float().argmax(2), torch.full(cum.shape[:2], 3))
    res["I_early_exit"] = {
        "config_early_exit_threshold": ad.model.early_exit_threshold,
        "config_early_exit_step": ad.model.early_exit_step,
        "default_call_vs_exit_at_step3": cmp(dflt[valid], off[valid]),
        "weighted_exit_vs_exit_at_step3": cmp(wtd[valid], off[valid]),
        "lm_head_last_hidden_vs_exit_at_step3": cmp(lm_last[valid], off[valid]),
        "threshold1_exit_step_histogram": torch.bincount(exit_step_thr1[valid].flatten(), minlength=4).tolist(),
        "note_weighted_exit_call": "use_weighted_exit=True is unreachable while config early_exit_threshold=1.0 "
                                   "(exit_threshold=None falls back to it); mixture computed manually below",
        "manual_weighted_mixture_vs_exit_at_step3": cmp(weighted_manual[valid], off[valid]),
        "per_loop_readout_top1_agreement_with_final": per_loop_agree,
        "mean_exit_pdf_by_step": pdf[valid].mean(0).tolist(),
    }

    # ---------------- sanity: greedy next token on simple prompts ----------------------
    res["sanity_next_token"] = {PROMPTS[i]: tok.decode([int(clean_logits[i].argmax())]) for i in range(B)}

    # ---------------- throughput smoke ------------------------------------------------
    tp = {}
    for bs, L in [(64, 32), (128, 32), (64, 96)]:
        bb = ad.collate([[100 + (j % 50)] * L for j in range(bs)])
        ad.forward(bb)
        torch.cuda.synchronize(); t1 = time.time()
        for _ in range(3):
            ad.forward(bb, capture=Capture([(t, "post") for t in range(1, 5)], torch.full((bs, 2), L - 1)))
        torch.cuda.synchronize()
        tp[f"bs{bs}_len{L}"] = {"sec_per_batch": (time.time() - t1) / 3, "seq_per_sec": 3 * bs / (time.time() - t1)}
    res["throughput"] = tp
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["wall_sec"] = time.time() - t0
    (OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("config",)}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
