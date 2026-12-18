"""Pilot v2 analysis (CPU) for Stage 7 (claim audit markdown), Stage 9 (lexical controls), Stage 12 (dense reference),
Stage 13 (shared editors) and the v2 GPU budget / run log.

Usage: v2_analyze_misc.py [7] [9] [12] [13] [budget]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot, paired_diff  # noqa: E402
from looplens.v2.core import reader_predict  # noqa: E402

OUT = ROOT / "results/pilot_v2"
FIG = ROOT / "figures/v2"
pct = lambda x: f"{100 * x:.1f}"


# ----------------------------------------------------------------------------------------------- Stage 7
def stage7():
    m1 = pd.read_csv(OUT / "stage7/v1_caseB_reproduction.csv")
    M = pd.read_csv(OUT / "matched_probe_editor.csv")
    L = []
    w = lambda s="": L.append(s)
    w("# v1 claim audit (Pilot v2, Stage 7)")
    w()
    w("## 1. How v1 computed “Case B: 13/72”")
    w()
    w("Reproduced exactly by `scripts/v2_stage7_audit.py` (part 1) from the v1 result files; the count is **13/72** again.")
    w()
    w("| check | v1 implementation | consequence |")
    w("|---|---|---|")
    w("| same task format? | **No.** Probe gap: Stage-2 ridge probe on Stage-1 *sentences*; editor gap: Stage-4 *codebook* causal test | probe and editor are measured on different inputs |")
    w("| same token position? | Nominally both the class-word token (sentence P1 vs codebook query token), but in different contexts | not the same states |")
    w("| same loop / site? | Yes: same site names (post-norm or layer 12 of loops 1–4) | — |")
    w("| same evaluation examples? | **No.** Probe: Stage-1 test scenes (8 unseen template families); editor: codebook test worlds 0–299 | gaps are not paired |")
    w("| same preprocessing? | Yes for the count: raw probe vs raw (uncalibrated) direct editor | target-centred probes were not mixed in |")
    w("| how are the 72 obtained? | 4 domains × 2 site groups (post, L12) × 9 ordered pairs (target loop 1–3, source = any other of loops 1–4) | — |")
    w("| double counting? | **Yes.** The same loop pair is counted once at post-norm and once at layer 12 | of the 13, 4 loop pairs appear at both sites → **9 distinct (domain, loop-pair)** |")
    w("| loop 4 role? | Target never (correct); **source allowed** | 2 of the 13 have loop 4 as source (symbol post L4→L1, weekday L12 L4→L1) |")
    w("| integer | included in the 72 (0 hits) | the brief asks to report integer separately |")
    w()
    w("### All 72 v1 comparisons")
    w()
    w("| domain | site | src→tgt | probe native (tgt) | probe transfer | probe gap | editor native | editor direct | editor gap [95% CI] | Case B (v1) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in m1.iterrows():
        w(f"| {r.domain} | {r.group} | L{r.src_loop}→L{r.tgt_loop} | {pct(r.probe_native_tgt)} | {pct(r.probe_transfer)} | {pct(r.probe_gap)} | "
          f"{pct(r.native)} | {pct(r.direct)} | {pct(r.editor_gap)} [{pct(r.lo)}, {pct(r.hi)}] | {'**yes**' if r.caseB_v1 else ''} |")
    w()
    w("## 2. Matched comparison (same codebook prompts, query token, site, worlds and items)")
    w()
    w("Readers: ridge OVR trained on clean edtrain states (worlds 0–191, α on 192–239) at loop i, evaluated on clean states of the "
      "same test items at loop j. A raw · B source-only standardisation · C target-loop centring · D target standardisation "
      "(C, D use unlabeled target statistics). Editor: v1 native and direct runs on the very same items (v1 test) or the frozen "
      "Stage-8 run (v2 confirmation). C/D probes are compared only with the editors calibrated by the same statistics "
      "(C2ctr, C2std), never with raw direct transfer. Case B (matched) = native ≥ 90%, full patch ≥ 90%, probe gap A ≤ 5 pp and editor gap ≥ 20 pp.")
    w()
    for ws in M.world_set.unique():
        x = M[M.world_set == ws]
        w(f"### {ws} ({x.n_worlds.iloc[0]} worlds)")
        w()
        w("| domain | site | src→tgt | reader native | reader transfer A / B / C / D | probe gap A [CI] | reader(h_j′) → target | editor native | direct | editor gap [CI] | calibrated editor C / D | local decode native / direct | Case B matched |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in x.iterrows():
            cal = (f"{pct(r.editor_calibrated_C)} / {pct(r.editor_calibrated_D)}" if "editor_calibrated_C" in r and pd.notna(r.get("editor_calibrated_C"))
                   else "–")
            w(f"| {r.domain} | {r.group} | L{r.src_loop}→L{r.tgt_loop} | {pct(r.reader_native_A)} | {pct(r.reader_transfer_A)} / {pct(r.reader_transfer_B)} / "
              f"{pct(r.reader_transfer_C)} / {pct(r.reader_transfer_D)} | {pct(r.probe_gap_A)} [{pct(r.probe_gap_A_lo)}, {pct(r.probe_gap_A_hi)}] | "
              f"{pct(r.reader_cf_target_decoded)} | {pct(r.editor_native)} | {pct(r.editor_direct)} | {pct(r.editor_gap)} [{pct(r.editor_gap_lo)}, {pct(r.editor_gap_hi)}] | "
              f"{cal} | {pct(r.local_decode_native)} / {pct(r.local_decode_direct)} | {'**yes**' if r.caseB_matched_raw else ''} |")
        w()
    w("## 3. Counts")
    w()
    w("| world set | domain | site | comparisons | Case B (matched, point) | Case B (matched, CI: gap_A upper ≤ 5 and editor lower ≥ 20) | distinct loop pairs (both sites merged) |")
    w("|---|---|---|---|---|---|---|")
    for (ws, d, g), x in M.groupby(["world_set", "domain", "group"], sort=False):
        w(f"| {ws} | {d} | {g} | {len(x)} | {int(x.caseB_matched_raw.sum())} | {int(x.caseB_matched_raw_ci.sum())} | |")
    for ws, x in M.groupby("world_set", sort=False):
        hits = x[x.caseB_matched_raw]
        distinct = hits.groupby(["domain", "src_loop", "tgt_loop"]).size()
        main = hits[hits.domain.isin(["weekday", "month"])]
        w(f"| **{ws} total** | all | both | {len(x)} | {int(x.caseB_matched_raw.sum())} | {int(x.caseB_matched_raw_ci.sum())} | {len(distinct)} "
          f"(weekday+month: {main.groupby(['domain', 'src_loop', 'tgt_loop']).size().shape[0]}) |")
    w()
    w("## 4. v1 Case B vs matched Case B (v1 test worlds, same 72 comparisons)")
    w()
    a = m1.rename(columns={"src_loop": "src_loop", "tgt_loop": "tgt_loop"})[["domain", "group", "src_loop", "tgt_loop", "caseB_v1", "probe_gap"]]
    b = M[M.world_set == "v1_test"][["domain", "group", "src_loop", "tgt_loop", "caseB_matched_raw", "probe_gap_A", "editor_gap",
                                    "caseB_matched_ctr", "editor_gap_C"]]
    j = a.merge(b, on=["domain", "group", "src_loop", "tgt_loop"], how="outer")
    w("| domain | site | src→tgt | v1 Case B | v1 probe gap (sentences) | matched probe gap (codebook) | matched editor gap | matched Case B | editor gap after matched target-centring (C2ctr) | Case B with C-calibrated probe + editor |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in j[j.caseB_v1.fillna(False) | j.caseB_matched_raw.fillna(False)].iterrows():
        gC = "–" if pd.isna(r.editor_gap_C) else pct(r.editor_gap_C)
        w(f"| {r.domain} | {r.group} | L{int(r.src_loop)}→L{int(r.tgt_loop)} | {'yes' if r.caseB_v1 else 'no'} | {pct(r.probe_gap)} | {pct(r.probe_gap_A)} | "
          f"{pct(r.editor_gap)} | {'yes' if r.caseB_matched_raw else 'no'} | {gC} | {'yes' if r.caseB_matched_ctr else 'no'} |")
    both = int((j.caseB_v1.fillna(False) & j.caseB_matched_raw.fillna(False)).sum())
    w()
    w(f"v1-only: {int((j.caseB_v1.fillna(False) & ~j.caseB_matched_raw.fillna(False)).sum())}; both: {both}; "
      f"matched-only: {int((~j.caseB_v1.fillna(False) & j.caseB_matched_raw.fillna(False)).sum())}.")
    (OUT / "v1_claim_audit.md").write_text("\n".join(L) + "\n")
    print("wrote v1_claim_audit.md")


# ----------------------------------------------------------------------------------------------- Stage 9
def stage9():
    S9 = OUT / "stage9"
    rows, crows = [], []
    for f in sorted(S9.glob("reader_transfer_*_*.csv")):
        r = pd.read_csv(f)
        for (task, pos), x in r.groupby(["task", "position"]):
            emb = x[x.group == "emb"].acc.iloc[0]
            for g in ("post", "L12"):
                y = x[(x.group == g)]
                y13 = y[(y.src_loop <= 3) & (y.tgt_loop <= 3)]
                rows.append(dict(domain=x.domain.iloc[0], task=task, position=pos, group=g, emb_baseline=emb,
                                 within=y13[y13.src_loop == y13.tgt_loop].acc.mean(), cross=y13[y13.src_loop != y13.tgt_loop].acc.mean(),
                                 worst_cross=y13[y13.src_loop != y13.tgt_loop].acc.min(),
                                 cross_incl_loop4=y[y.src_loop != y.tgt_loop].acc.mean()))
    RT = pd.DataFrame(rows)
    RT.to_csv(S9 / "reader_transfer_summary.csv", index=False)
    for f in sorted(S9.glob("runs_test_*_*.parquet")):
        df = pd.read_parquet(f)
        for (pos, g), x in df.groupby(["position", "group"]):
            x = x.assign(succ=x.success.astype(float))
            for (c, i, j), y in x.groupby(["cond", "src_loop", "tgt_loop"]):
                e, lo, hi = cluster_boot(y.succ.values, y.world.values)
                crows.append(dict(domain=df.domain.iloc[0], task=df.task.iloc[0], position=pos, group=g, cond=c, src_loop=i, tgt_loop=j,
                                  n=len(y), success=e, lo=lo, hi=hi, success_eligible=y[y.eligible].succ.mean(),
                                  eligible=y.eligible.mean(), local_decode_target=y.local_decode_target.astype(float).mean()
                                  if "local_decode_target" in y and y.local_decode_target.notna().any() else np.nan))
    CT = pd.DataFrame(crows)
    CT.to_csv(S9 / "lexical_causal_results.csv", index=False)
    # pooled over the 6 ordered pairs (cross) and the 3 target loops (target-only conditions)
    L = []
    w = lambda s="": L.append(s)
    pr = {"A": "Codebook … The selected day/month is X. Its code is", "B": "Codebook … Today is X. The code for {tomorrow, yesterday, the day after tomorrow} is (3 phrasings)",
          "C": "(no codebook) [lead-in] Today is X. {Tomorrow, Yesterday, The day after tomorrow} is (3 phrasings)"}
    w("# Stage 9 — lexical controls (weekday, month)")
    w()
    for dom in ("weekday", "month"):
        cf = S9 / f"calib_{dom}.json"
        if not cf.exists():
            continue
        calib = json.loads(cf.read_text())
        w(f"## {dom}: calibration (100 calibration worlds; rules fixed in PILOT_V2_PLAN.md)")
        w()
        w("| task | prompt | clean acc. | eligible | best neutral position (it2_post oracle patch) | qualifies (≥ 0.5)? |")
        w("|---|---|---|---|---|---|")
        for t, v in calib["tasks"].items():
            w(f"| {t} | {pr[t]} | {pct(v['clean_acc'])}% | {pct(v['eligible'])}% | {v.get('selected_position')} ({pct(v.get('selected_it2post_patch', np.nan))}%) | "
              f"{v.get('qualifies')} |")
        tb = calib["tasks"].get("B", {})
        if "degradation_trials" in tb:
            w()
            w("Task B degradation (forward ops +1/+2 only; table = both answers + random others, never the mentioned class):")
            w()
            for k, v in tb["degradation_trials"].items():
                w(f"* {k}-way: clean acc. source {pct(v['clean_acc_src'])}%, counterfactual {pct(v['clean_acc_cf'])}%, eligible {pct(v['eligible'])}% (chance {pct(v['chance'])}%)")
            w(f"* decision: {tb.get('decision', 'n_way_used = ' + str(tb.get('n_way_used')))} → Task B **INCONCLUSIVE**; fallback Task C (no codebook) added as a logged deviation.")
        w()
        for f in sorted(S9.glob(f"calib_patch_*{dom}.csv")):
          xx = pd.read_csv(f)
          for task, x in xx.groupby("task"):
            w(f"Oracle single-position patch success, {dom} task {task}, calibration worlds 0–39 (`{f.name}`; suffix_all = all tokens after X):")
            w()
            pv = x.pivot_table(index="position", columns="site", values="patch_success")
            w("| position | " + " | ".join(pv.columns) + " |")
            w("|---|" + "---|" * len(pv.columns))
            for p_, r in pv.iterrows():
                w(f"| {p_} | " + " | ".join("–" if np.isnan(v) else pct(v) for v in r.values) + " |")
            w()
    w("## Cross-loop reader transfer on clean test states (A raw; loops 1–3)")
    w()
    w("| domain | task | position | site | input-embedding baseline | within-loop | cross-loop mean | worst cross | cross incl. loop 4 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in RT.iterrows():
        w(f"| {r.domain} | {r.task} | {r.position} | {r.group} | {pct(r.emb_baseline)} | {pct(r.within)} | {pct(r.cross)} | {pct(r.worst_cross)} | {pct(r.cross_incl_loop4)} |")
    w()
    w("## Causal test (300 test worlds; pooled: target-only conditions over loops 1–3, transfer conditions over the 6 ordered pairs)")
    w()
    w("| domain | task | position | site | C0 identity | C1 native | C2 direct | C3 pred. transplant | C4 oracle src δ | C5 target patch | C8 random | eligible | eligible-only native / direct | local decode native / direct |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (dom, task, pos, g), x in CT.groupby(["domain", "task", "position", "group"]):
        if pos == "suffix_all":
            continue
        cell = lambda c: pct(x[x.cond == c].success.mean()) if (x.cond == c).any() else "–"
        ld = lambda c: pct(x[x.cond == c].local_decode_target.mean()) if (x.cond == c).any() else "–"
        el = lambda c: pct(x[x.cond == c].success_eligible.mean()) if (x.cond == c).any() else "–"
        w(f"| {dom} | {task} | {pos} | {g} | {cell('C0_identity')} | {cell('C1_native')} | {cell('C2_direct')} | {cell('C3_pred_transplant')} | "
          f"{cell('C4_oracle_src_delta')} | {cell('C5_target_patch')} | {cell('C8_random_nm')} | {pct(x.eligible.mean())} | {el('C1_native')} / {el('C2_direct')} | {ld('C1_native')} / {ld('C2_direct')} |")
    w()
    w("Multi-position suffix patch (all tokens after X replaced by the counterfactual's, one loop's post-norm; worlds 0–99):")
    w()
    for (dom, task), x in CT[CT.cond == "C5_suffix_multipos_patch"].groupby(["domain", "task"]):
        w(f"* {dom} task {task}: " + ", ".join(f"loop {int(r.tgt_loop)} {pct(r.success)}%" for _, r in x.iterrows()))
    w()
    w("Per-pair results: `lexical_causal_results.csv`.")
    (S9 / "lexical_summary.md").write_text("\n".join(L) + "\n")
    print("wrote stage9 summary")


# ----------------------------------------------------------------------------------------------- Stage 12
def stage12():
    import matplotlib.pyplot as plt
    import torch
    S12 = OUT / "stage12"
    C12 = ROOT / "cache/pilot_v2/stage12"
    info = json.loads((S12 / "prep_info.json").read_text())
    G = info["sites"]
    df = pd.read_parquet(S12 / "runs_test_weekday.parquet")
    z = np.load(C12 / "test_clean.npz")
    items = json.loads((C12 / "test_items.json").read_text())
    f = torch.load(C12 / "fit.pt", weights_only=False)
    valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
    y = np.array([CLASSES["weekday"].index(items[i]["query"]) for i in valid])
    rows = []
    for g, sites in G.items():
        for i in (1, 2, 3, 4):
            for j in (1, 2, 3, 4):
                acc = (reader_predict(f["readers"][sites[i - 1]], z[sites[j - 1]][valid]) == y).mean()
                rows.append(dict(model="Qwen2.5-1.5B", group=g, src=i, tgt=j, reader_acc=acc))
    emb_acc = (reader_predict(f["readers"]["emb"], z["emb"][valid]) == y).mean()
    RT = pd.DataFrame(rows)
    # norms and update cosine across quarters (same relative offset)
    L_ = info["L"]
    H = [z["emb"][valid]] + [z[f"it1_L{l:02d}"][valid] for l in range(1, L_ + 1)]
    norms = [float(np.linalg.norm(h, axis=1).mean()) for h in H]
    D = [H[l] - H[l - 1] for l in range(1, L_ + 1)]
    ctr = lambda X: X - X.mean(0)
    mcos = lambda A, B: float(((A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)).mean())
    q = L_ // 4
    ucos = []
    for a in range(1, 5):
        for b in range(a + 1, 5):
            vals = [mcos(ctr(D[(a - 1) * q + o]), ctr(D[(b - 1) * q + o])) for o in range(q)]
            svals = [mcos(ctr(H[(a - 1) * q + o + 1]), ctr(H[(b - 1) * q + o + 1])) for o in range(q)]
            ucos.append(dict(qa=int(a), qb=int(b), upd_cos_ctr=np.mean(vals), state_cos_ctr=np.mean(svals),
                             upd_cos_first_layer_of_quarter=vals[0]))
    UC = pd.DataFrame(ucos)
    # causal summary
    crow = []
    for (g, c, i, j), x in df.groupby(["group", "cond", "src_q", "tgt_q"]):
        e, lo, hi = cluster_boot(x.success.astype(float).values, x.world.values)
        crow.append(dict(model="Qwen2.5-1.5B", group=g, cond=c, src=i, tgt=j, success=e, lo=lo, hi=hi, n=len(x)))
    CR = pd.DataFrame(crow)
    # valid targets: native editor and target patch both >= 80% at that site (otherwise the site is not a causal mediator)
    okt = {(g, t) for g in G for t in (1, 2, 3)
           if CR[(CR.group == g) & (CR.cond == "C1_native") & (CR.tgt == t)].success.iloc[0] >= 0.8
           and CR[(CR.group == g) & (CR.cond == "C5_target_patch") & (CR.tgt == t)].success.iloc[0] >= 0.8}
    pooled = lambda T, c, g: T[(T.cond == c) & (T.group == g) & T.tgt.map(lambda t: (g, t) in okt)
                               & ((T.src != T.tgt) if c not in ("C1_native", "C5_target_patch", "C0_identity", "C8_random_nm") else True)].success.mean()
    ouro = pd.read_csv(OUT / "delta_transplant_results.csv")
    ouro = ouro[(ouro.domain == "weekday") & (ouro.world_set == "v1_test")]
    po = lambda c, g: ouro[(ouro.cond == c) & (ouro.group == g) & ((ouro.src_loop != ouro.tgt_loop) if c not in ("C1_native", "C5_target_patch") else True)].success.mean()
    comp = []
    for c in ["C1_native", "C2_direct", "C3_pred_transplant", "C4_oracle_src_delta", "C7_nm_oracle_src", "C5_target_patch"]:
        comp.append(dict(cond=c, ouro_post=po(c, "post"), ouro_L12=po(c, "L12"), qwen_end=pooled(CR, c, "end"), qwen_mid=pooled(CR, c, "mid")))
    CP = pd.DataFrame(comp)
    pd.concat([RT.assign(kind="reader"), CR.assign(kind="causal")]).to_csv(S12 / "dense_reference.csv", index=False)
    CP.to_csv(S12 / "dense_vs_ouro_pooled.csv", index=False)
    UC.to_csv(S12 / "dense_update_cosine.csv", index=False)
    Ln = []
    w = lambda s="": Ln.append(s)
    w("# Stage 12 — dense Transformer reference (Qwen2.5-1.5B, weekday codebook T2)")
    w()
    w(f"Model `{info['model']}@{info['revision'][:7]}`, {L_} layers, d = {info['d']}. Quarter-boundary sites {G['end']} ('end'), "
      f"mid-quarter sites {G['mid']} ('mid'). Calibration clean accuracy {pct(info['calibration']['T2']['clean_acc'])}% "
      f"(eligible {pct(info['calibration']['T2']['eligible'])}%). **Reference only**: not matched in size, depth, training data or objective.")
    w()
    w("## Pooled causal success (%) over ordered pairs among quarters/loops 1–3 whose TARGET site is a valid causal mediator")
    w()
    w(f"Valid Qwen targets (native and target patch ≥ 80%): {sorted(okt)}. The quarter-3 end site (layer 21) and the mid-quarter-3 "
      "site (layer 18; native 40%) are not valid: by then the query token no longer carries the answer to the output position. "
      "All Ouro targets (loops 1–3) are valid.")
    w()
    w("| condition | Ouro post | Ouro L12 | Qwen quarter-end | Qwen mid-quarter |")
    w("|---|---|---|---|---|")
    for _, r in CP.iterrows():
        w(f"| {r.cond} | {pct(r.ouro_post)} | {pct(r.ouro_L12)} | {pct(r.qwen_end)} | {pct(r.qwen_mid)} |")
    w()
    w("## Per pair (Qwen)")
    w()
    w("| site group | src→tgt | C2 direct | C3 transplant | C4 oracle src δ | C7 norm-matched | native (tgt) | target patch |")
    w("|---|---|---|---|---|---|---|---|")
    for g in ("end", "mid"):
        for i in (1, 2, 3):
            for j in (1, 2, 3):
                if i == j:
                    continue
                cv = lambda c, s=i: CR[(CR.group == g) & (CR.cond == c) & (CR.src == s) & (CR.tgt == j)].success
                fv = lambda s: pct(s.iloc[0]) if len(s) else "–"
                w(f"| {g} | Q{i}→Q{j} | {fv(cv('C2_direct'))} | {fv(cv('C3_pred_transplant'))} | {fv(cv('C4_oracle_src_delta'))} | "
                  f"{fv(cv('C7_nm_oracle_src'))} | {fv(cv('C1_native', j))} | {fv(cv('C5_target_patch', j))} |")
    w()
    w(f"## Readers (query token; input-embedding baseline {pct(emb_acc)}%)")
    w()
    for g in ("end", "mid"):
        x = RT[RT.group == g]
        cross = x[(x.src != x.tgt) & (x.src <= 3) & (x.tgt <= 3)].reader_acc
        w(f"* {g}: within {pct(x[x.src == x.tgt].reader_acc.mean())}%, cross (q1–q3) mean {pct(cross.mean())}%, worst {pct(cross.min())}%")
    w()
    w("## Norms and update cosine across quarters (same relative layer offset, centred)")
    w()
    w("Mean ‖h‖ at the query token by layer: " + ", ".join(f"{n:.0f}" for n in norms))
    w()
    w("| quarters | update cos (centred) | state cos (centred) | first layer of quarter |")
    w("|---|---|---|---|")
    for _, r in UC.iterrows():
        w(f"| Q{int(r.qa)}–Q{int(r.qb)} | {r.upd_cos_ctr:.2f} | {r.state_cos_ctr:.2f} | {r.upd_cos_first_layer_of_quarter:.2f} |")
    (S12 / "dense_summary.md").write_text("\n".join(Ln) + "\n")
    # figure
    P.setup()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2))
    ax = axes[0]
    cols = [("ouro_post", "Ouro · loop post-norm", P.SLOTS[0]), ("ouro_L12", "Ouro · loop layer 12", P.SLOTS[1]),
            ("qwen_end", "Qwen · quarter end", P.SLOTS[2]), ("qwen_mid", "Qwen · mid-quarter", P.SLOTS[3])]
    xs = np.arange(len(CP))
    for k, (c, lab, col) in enumerate(cols):
        ax.bar(xs + (k - 1.5) * 0.2, CP[c] * 100, 0.19, color=col, label=lab)
    ax.set_xticks(xs, [c.split("_", 1)[1].replace("_", " ") for c in CP.cond], rotation=20, ha="right")
    ax.set_ylabel("causal success (%)"); ax.set_ylim(0, 105); ax.grid(axis="y")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    ax.set_title("weekday codebook, pooled over ordered pairs (Qwen: valid targets only; v1 test worlds)", loc="left")
    ax = axes[1]
    ax.plot(range(L_ + 1), norms, color=P.SLOTS[2], lw=1.5)
    for l in (q, 2 * q, 3 * q):
        ax.axvline(l, color=P.AXIS, lw=0.8, ls="--")
    ax.set_xlabel("layer (0 = embedding)"); ax.set_ylabel("mean ‖h‖ (query token)"); ax.set_yscale("log"); ax.grid(axis="y")
    ax.set_title("Qwen2.5-1.5B residual-stream norm (dashed = quarter boundaries)", loc="left")
    fig.tight_layout()
    P.save(fig, FIG / "dense_vs_ouro")
    print("wrote stage12 summary")


# ----------------------------------------------------------------------------------------------- Stage 13
def stage13():
    import matplotlib.pyplot as plt
    S13 = OUT / "stage13"
    rows = []
    for f in sorted(S13.glob("runs_test_*.parquet")):
        df = pd.read_parquet(f)
        d = df.domain.iloc[0]
        rep = json.loads((S13 / f"fit_report_{d}.json").read_text())
        for (m, t), x in df.groupby(["method", "loop"]):
            e, lo, hi = cluster_boot(x.success.astype(float).values, x.world.values)
            rows.append(dict(domain=d, method=m, loop=t, success=e, lo=lo, hi=hi, n=len(x), params=rep["params"][m],
                             labelled_pairs=rep["labelled_pairs"][m]))
        base = df[df.method == "M2"].set_index(["world", "query", "loop"]).success.astype(float)
        for m in df.method.unique():
            x = df[df.method == m].set_index(["world", "query", "loop"]).success.astype(float).reindex(base.index)
            e, lo, hi = paired_diff(x.values, base.values, [k[0] for k in base.index])
            rows.append(dict(domain=d, method=m, loop="mean_minus_M2", success=e, lo=lo, hi=hi, n=len(x)))
    R = pd.DataFrame(rows)
    R.to_csv(S13 / "shared_editor_results.csv", index=False)
    L = []
    w = lambda s="": L.append(s)
    w("# Stage 13 — low-cost shared editors (post-norm, loops 1–3, v1 test worlds; exploratory)")
    w()
    w("All methods see the same 192 fit worlds once (M1full: 3× the labels, reference only); λ on validation worlds; rank r = N−1 "
      "(M6: 2r). Params = 2·d·rank + 2·d per editor (+ per-loop statistics for M5).")
    w()
    w("| domain | method | loop 1 | loop 2 | loop 3 | mean | worst loop | Δ mean vs M2 [CI] | params | labelled pairs |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    names = {"M1": "M1 loop-specific (matched)", "M1full": "M1full loop-specific (all worlds, 3× labels)", "M2": "M2 shared 1–3",
             "M3": "M3 shared 2–3", "M4": "M4 loop-1 + shared 2–3", "M5": "M5 shared 1–3 + per-loop centre/scale",
             "M6": "M6 shared 1–3, rank 2r"}
    for d, x in R.groupby("domain", sort=False):
        for m in ["M1", "M1full", "M2", "M3", "M4", "M5", "M6"]:
            y = x[(x.method == m) & (x.loop != "mean_minus_M2")]
            if y.empty:
                continue
            v = {int(r.loop): r.success for _, r in y.iterrows()}
            dm = x[(x.method == m) & (x.loop == "mean_minus_M2")].iloc[0]
            w(f"| {d} | {names[m]} | {pct(v[1])} | {pct(v[2])} | {pct(v[3])} | {pct(np.mean(list(v.values())))} | {pct(min(v.values()))} | "
              f"{100 * dm.success:+.1f} [{100 * dm.lo:+.1f}, {100 * dm.hi:+.1f}] | {int(y.params.iloc[0]):,} | {int(y.labelled_pairs.iloc[0]):,} |")
    w()
    for f in sorted(S13.glob("test_info_*.json")):
        i = json.loads(f.read_text())
        w(f"* {i['domain']}: {i['n_runs']:,} causal runs, inference {i['inference_sec']:.0f} s on 1 B300; editor fitting ≤ 5 s each on CPU (see fit_report_*.json)")
    (S13 / "shared_editor.md").write_text("\n".join(L) + "\n")
    P.setup()
    doms = [d for d in ("weekday", "month", "symbol") if d in R.domain.unique()]
    fig, axes = plt.subplots(1, len(doms), figsize=(3.6 * len(doms), 3.2), squeeze=False, sharey=True)
    for k, d in enumerate(doms):
        ax = axes[0, k]
        for t, col in zip((1, 2, 3), ("#9cc8f7", "#4a92e6", "#0a2a57")):
            y = R[(R.domain == d) & (R.loop == t)].set_index("method").reindex(["M1", "M1full", "M2", "M3", "M4", "M5", "M6"])
            ax.bar(np.arange(7) + (t - 2) * 0.27, y.success * 100, 0.26, color=col, label=f"loop {t}")
        ax.set_xticks(range(7), ["M1", "M1full", "M2", "M3", "M4", "M5", "M6"])
        ax.set_ylim(0, 105); ax.grid(axis="y"); ax.set_title(d, loc="left")
        if k == 0:
            ax.set_ylabel("causal success (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=3)
    fig.suptitle("Shared vs loop-specific editors (post-norm, v1 test worlds). M1 loop-specific · M2 shared 1–3 · M3 shared 2–3 · "
                 "M4 loop-1 + shared 2–3 · M5 shared + per-loop centre/scale · M6 shared rank 2r", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    P.save(fig, FIG / "shared_editors")
    print("wrote stage13 summary")


# ----------------------------------------------------------------------------------------------- budget
def budget():
    jobs = sorted({int(p.name.split("-")[-1].split(".")[0]) for p in (ROOT / "logs/v2").glob("slurm-*.out")})
    fmt = "JobID,JobName%30,State,Elapsed,ElapsedRaw,AllocTRES%60"
    out = subprocess.run(["sacct", "-n", "-P", "-X", "-j", ",".join(map(str, jobs)), "--format", fmt], capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        jid, name, state, el, raw, tres = line.split("|")
        ngpu = 1
        for t in tres.split(","):
            if t.startswith("gres/gpu="):
                ngpu = int(t.split("=")[1])
        log = next((ROOT / "logs/v2").glob(f"slurm-*-{jid}.out"), None)
        cmd = ""
        if log is not None:
            for l in log.read_text(errors="ignore").splitlines():
                if l.startswith("CMD:"):
                    cmd = l[4:].strip()
                    break
        rows.append(dict(job=int(jid), name=name, state=state, elapsed=el, gpu_hours=int(raw) * ngpu / 3600, command=cmd,
                         log=str(log.relative_to(ROOT)) if log else ""))
    B = pd.DataFrame(rows)
    # peak GPU memory: each job's info json (mapped from its command line; torch.cuda.max_memory_allocated)
    def info_file(cmd):
        a = cmd.split()
        if not a:
            return None
        sc, ar = Path(a[0]).name, a[1:]
        m = {"v2_smoke.py": lambda: "smoke_v2.json",
             "v2_stage8_transplant.py": lambda: (f"stage8/info_val_edtrain_{ar[1]}.json" if ar[0] == "val"
                                                 else f"stage8/info_{ar[0]}_{ar[2]}_{ar[1]}.json"),
             "v2_stage9_lexical.py": lambda: (f"stage9/calib_{ar[1]}.json" if ar[0] == "calib"
                                              else f"stage9/test_info_{ar[1]}.json" if ar[0] == "test" else None),
             "v2_stage10_layerwise.py": lambda: "stage10/info.json", "v2_stage11_jacobian.py": lambda: "stage11/info.json",
             "v2_stage12_dense.py": lambda: f"stage12/{ar[0]}_info.json",
             "v2_stage13_shared.py": lambda: f"stage13/test_info_{ar[1]}.json"}.get(sc)
        return m() if m else None

    def peak_of(row):
        if row.state != "COMPLETED":
            return np.nan
        f = info_file(row.command)
        try:
            return float(json.loads((OUT / f).read_text())["peak_mem_gb"]) if f else np.nan
        except Exception:
            return np.nan
    B["peak_gpu_mem_gb"] = B.apply(peak_of, axis=1)
    v1 = json.loads((ROOT / "results/pilot_v1/budget.json").read_text())
    v1h = v1.get("total_gpu_hours", v1.get("gpu_hours_total", 1.69))
    tot = float(B.gpu_hours.sum())
    (OUT / "budget_v2.json").write_text(json.dumps({"v2_gpu_hours": tot, "v1_gpu_hours": v1h, "cumulative_gpu_hours": tot + v1h,
                                                    "cap_v2": 6.0, "jobs": rows}, indent=1, default=str))
    L = ["# Pilot v2 run log", "", f"New GPU budget 6 GPU-h; used **{tot:.2f} GPU-h** over {len(B)} Slurm jobs (B300q, 1 GPU each, `sbatch` only; "
         f"from `sacct`). Cumulative with v1 ({v1h:.2f} GPU-h): **{tot + v1h:.2f} GPU-h**.", "",
         "| job | name | command | state | wall | GPU-h | peak GPU mem (GB) | log |", "|---|---|---|---|---|---|---|---|"]
    for _, r in B.iterrows():
        pk = f"{r.peak_gpu_mem_gb:.1f}" if pd.notna(r.peak_gpu_mem_gb) else "not recorded (no info file for this step)"
        L.append(f"| {r.job} | {r['name']} | `{r.command}` | {r.state} | {r.elapsed} | {r.gpu_hours:.3f} | {pk} | {r.log} |")
    (OUT / "RUN_LOG.md").write_text("\n".join(L) + "\n")
    print(f"v2 GPU-h {tot:.3f}; cumulative {tot + v1h:.3f}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"7": stage7, "9": stage9, "12": stage12, "13": stage13, "budget": budget}[s]()
