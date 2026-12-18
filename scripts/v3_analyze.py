"""Pilot v3 analysis (CPU).

  v3_analyze.py s14 SET      SET in {explore, confirm}: cosine-matched controls tables, CIs, bins, checks, figures
  v3_analyze.py s16 SET      unlabeled scaling + fair native calibration
  v3_analyze.py s17 SET      shared editors, leave-one-loop-out, capacity; geometry figure
  v3_analyze.py s18          binding task tables / figure
Random directions are averaged within item, items within world; paired world bootstrap (2000, seed 3101), stratified
by domain when pooling. Outputs: results/pilot_v3/<stage>/ and figures/v3/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.evaluation.plotting import CONTROL, INK, INK2, SLOTS, save, setup  # noqa: E402
from looplens.v3.stats import boot_mean, paired  # noqa: E402

RUNS = ROOT / "results/pilot_v3/runs"
RES = ROOT / "results/pilot_v3"
FIG = ROOT / "figures/v3"
DOMS = ["weekday", "month", "symbol"]
SETNS = {"explore": "explore_test", "confirm": "confirm_confirm3"}
PAIR_LBL = lambda i, j: f"L{i}→L{j}"  # noqa: E731


def load(setname, stage, doms=DOMS):
    out = []
    for d in doms:
        p = RUNS / f"{SETNS[setname]}_{d}_runs.parquet"
        if not p.exists():
            continue
        b = pd.read_parquet(RUNS / f"{SETNS[setname]}_{d}_blocks.parquet")
        b = b[b.stage == stage]
        r = pd.read_parquet(p)
        r = r[r.block.isin(b.block)].merge(b, on="block")
        it = pd.read_parquet(RUNS / f"{SETNS[setname]}_{d}_items.parquet")[["item", "world"]]
        r = r.merge(it, on="item")
        r["domain"] = d
        out.append(r)
    return pd.concat(out, ignore_index=True)


def wmeans(df, keys, value="success"):
    """runs -> item (mean over k) -> world."""
    it = df.groupby(keys + ["domain", "world", "item"], observed=True)[value].mean().reset_index()
    return it.groupby(keys + ["domain", "world"], observed=True)[value].mean().reset_index()


def pooled_world(wm, cond_col, cond, extra=None):
    g = wm[wm[cond_col] == cond]
    if extra is not None:
        g = g[extra(g)]
    return g.groupby(["domain", "world"], observed=True)["success" if "success" in g else g.columns[-1]].mean().reset_index()


def contrast(wm, a, b, mask=None, value="success", cond_col="cond"):
    g = wm if mask is None else wm[mask]
    wa = g[g[cond_col] == a].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
    wb = g[g[cond_col] == b].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
    return paired(wa, wb, value)


def ci_of(wm, cond, mask=None, value="success", cond_col="cond"):
    g = wm if mask is None else wm[mask]
    w = g[g[cond_col] == cond].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
    est, lo, hi, n = boot_mean(w, value)
    return est, lo, hi, n


# ============================================================================ Stage 14
S14_ORDER = ["A_target", "C_nm_src_oracle", "B_src_oracle", "I_other_world_cm", "I_other_world_nm", "E_cos_random",
             "J_cov_random", "K_subspace_random", "H_flip_perp", "G_projection", "F_wrong_class_cm", "F_wrong_class_nm",
             "D_random_nm"]
S14_LBL = {"A_target": "A target δ_j (oracle)", "C_nm_src_oracle": "C norm-matched source δ_i (=C7)",
           "B_src_oracle": "B source δ_i (=C4)", "I_other_world_cm": "I_cm other-world δ ⊥, cos-matched",
           "I_other_world_nm": "I other-world δ, norm-matched", "E_cos_random": "E isotropic ⊥, cos+norm-matched",
           "J_cov_random": "J covariance ⊥, cos+norm-matched", "K_subspace_random": "K semantic-subspace ⊥, matched",
           "H_flip_perp": "H ∥ − ⊥ (flipped ⊥ of C)", "G_projection": "G projection only (∥ of C)",
           "F_wrong_class_cm": "F_cm wrong-class ⊥, cos-matched", "F_wrong_class_nm": "F wrong-class δ, norm-matched",
           "D_random_nm": "D isotropic random, norm-matched"}
FAMILY = {"A_target": SLOTS[3], "C_nm_src_oracle": SLOTS[2], "B_src_oracle": SLOTS[2], "I_other_world_cm": SLOTS[2],
          "I_other_world_nm": SLOTS[2], "E_cos_random": SLOTS[1], "J_cov_random": SLOTS[1], "K_subspace_random": SLOTS[1],
          "H_flip_perp": SLOTS[0], "G_projection": SLOTS[0], "F_wrong_class_cm": CONTROL, "F_wrong_class_nm": CONTROL,
          "D_random_nm": CONTROL}
S14_CONTRASTS = [("C_nm_src_oracle", "E_cos_random"), ("C_nm_src_oracle", "J_cov_random"),
                 ("C_nm_src_oracle", "K_subspace_random"), ("C_nm_src_oracle", "G_projection"),
                 ("C_nm_src_oracle", "H_flip_perp"), ("C_nm_src_oracle", "F_wrong_class_cm"),
                 ("C_nm_src_oracle", "I_other_world_cm"), ("I_other_world_cm", "E_cos_random"),
                 ("J_cov_random", "E_cos_random"), ("K_subspace_random", "E_cos_random"),
                 ("A_target", "C_nm_src_oracle"), ("E_cos_random", "D_random_nm")]
PAIRS14 = [(1, 3), (3, 1), (2, 3)]


def classify(c_e):
    if c_e["diff"] >= 0.10 and c_e["lo"] > 0:
        return "A"
    if c_e["lo"] >= -0.05 and c_e["hi"] <= 0.05:
        return "C-candidate"
    return "between"


def s14(setname):
    setup()
    import matplotlib.pyplot as plt
    out = RES / "stage14" / setname
    out.mkdir(parents=True, exist_ok=True)
    df = load(setname, 14)
    df["pair"] = [PAIR_LBL(i, j) for i, j in zip(df.src, df.tgt)]
    df.loc[df.cond == "E_cos_random_extra", "cond"] = "E32_extra"
    keys = ["group", "cond", "pair"]
    W = {v: wmeans(df[df.cond != "E32_extra"], keys, v) for v in ("success", "margin_change", "target_prob_change")}
    We = wmeans(df[(df.cond != "E32_extra") & df.eligible], keys, "success").rename(columns={"success": "success_eligible"})
    # ---------------- per-condition table
    rows = []
    for (g, c, p, d), x in W["success"].groupby(["group", "cond", "pair", "domain"], observed=True):
        est, lo, hi, n = boot_mean(x)
        m = (W["margin_change"].query("group==@g and cond==@c and pair==@p and domain==@d").margin_change.mean())
        tp = (W["target_prob_change"].query("group==@g and cond==@c and pair==@p and domain==@d").target_prob_change.mean())
        e = We.query("group==@g and cond==@c and pair==@p and domain==@d").success_eligible.mean()
        sub = df[(df.group == g) & (df.cond == c) & (df.pair == p) & (df.domain == d)]
        rows.append({"set": setname, "group": g, "domain": d, "pair": p, "cond": c, "success": est, "lo": lo, "hi": hi,
                     "success_eligible": e, "margin_change": m, "target_prob_change": tp, "n_worlds": n,
                     "n_items": sub.item.nunique(), "eligible_coverage": sub.groupby("item").eligible.first().mean(),
                     "n_dirs_per_item": sub.groupby("item").k.nunique().max()})
    T = pd.DataFrame(rows)
    T.to_csv(out / "cosine_matched_controls.csv", index=False)
    # per-world file
    PW = W["success"].merge(W["margin_change"], on=keys + ["domain", "world"]).merge(
        W["target_prob_change"], on=keys + ["domain", "world"]).merge(We, on=keys + ["domain", "world"], how="left")
    PW["set"] = setname
    PW.to_parquet(out / "cosine_matched_per_world.parquet", compression="zstd")
    # ---------------- paired CIs
    ci = []
    Ws = W["success"]
    for g in ("post", "L12"):
        for scope, mask_fn in ([(f"{d}|{p}", (lambda x, d=d, p=p: (x.domain == d) & (x.pair == p)))
                                for d in DOMS for p in [PAIR_LBL(*q) for q in PAIRS14]] +
                               [(f"{d}|pooled pairs", (lambda x, d=d: x.domain == d)) for d in DOMS] +
                               [("weekday+month|pooled pairs (PRIMARY)" if g == "post" else "weekday+month|pooled pairs",
                                 lambda x: x.domain.isin(["weekday", "month"]))]):
            for a, b in S14_CONTRASTS:
                m = (Ws.group == g) & mask_fn(Ws)
                if not ((Ws[m].cond == a).any() and (Ws[m].cond == b).any()):
                    continue
                r = contrast(Ws, a, b, m)
                for v in ("margin_change",):
                    Wm = W[v]
                    mm = (Wm.group == g) & mask_fn(Wm)
                    r2 = contrast(Wm, a, b, mm, v)
                ci.append({"set": setname, "group": g, "scope": scope, "a": a, "b": b, **r,
                           "diff_margin": r2["diff"], "lo_margin": r2["lo"], "hi_margin": r2["hi"]})
    CI = pd.DataFrame(ci)
    CI.to_csv(out / "cosine_matched_paired_ci.csv", index=False)
    # ---------------- Monte Carlo stability (core subset: post, weekday/month, L1->L3)
    mc = []
    core = df[(df.group == "post") & (df.pair == "L1→L3") & df.cond.isin(["E_cos_random", "E32_extra"])]
    for d, x in core.groupby("domain"):
        if not (x.cond == "E32_extra").any():
            continue
        it8 = x[x.k < 8].groupby(["world", "item"]).success.mean()
        it32 = x.groupby(["world", "item"]).success.mean()
        sd_dir = x.groupby(["world", "item"]).success.std().mean()
        w8 = it8.groupby("world").mean().reset_index().assign(domain=d)
        w32 = it32.groupby("world").mean().reset_index().assign(domain=d)
        r = paired(w32, w8)
        mc.append({"set": setname, "domain": d, "E_8dirs": w8.success.mean(), "E_32dirs": w32.success.mean(),
                   "diff_32_minus_8": r["diff"], "lo": r["lo"], "hi": r["hi"], "mean_within_item_sd": sd_dir,
                   "mc_se_8": sd_dir / np.sqrt(8), "n_worlds": r["n_worlds"],
                   "max_abs_item_diff": float((it32 - it8).abs().max())})
    pd.DataFrame(mc).to_csv(out / "monte_carlo_stability.csv", index=False)
    # ---------------- cosine / norm-ratio bins (item level)
    itm = df[df.cond != "E32_extra"].groupby(["group", "domain", "pair", "world", "item", "cond"], observed=True).agg(
        success=("success", "mean"), rel=("rel_norm", "first"), c=("cos_u", "first")).reset_index()
    cc = itm[itm.cond == "C_nm_src_oracle"][["group", "domain", "pair", "item", "c"]]
    rr = itm[itm.cond == "B_src_oracle"][["group", "domain", "pair", "item", "rel"]].rename(columns={"rel": "ratio"})
    itm = itm.drop(columns=["c", "rel"]).merge(cc, on=["group", "domain", "pair", "item"]).merge(
        rr, on=["group", "domain", "pair", "item"])
    itm["cos_bin"] = pd.cut(itm.c, [-1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    itm["ratio_bin"] = pd.cut(itm.ratio, [0, 0.5, 0.7, 0.9, 1.1, 1.5, 10])
    keep = ["C_nm_src_oracle", "E_cos_random", "J_cov_random", "K_subspace_random", "G_projection", "H_flip_perp",
            "B_src_oracle", "F_wrong_class_cm", "I_other_world_cm"]
    bins = []
    for bcol in ("cos_bin", "ratio_bin"):
        x = itm[itm.cond.isin(keep)].groupby(["group", "domain", bcol, "cond"], observed=True).agg(
            success=("success", "mean"), n_items=("item", "nunique")).reset_index().rename(columns={bcol: "bin"})
        x["bin_type"] = bcol
        x["bin"] = x["bin"].astype(str)
        bins.append(x)
    pd.concat(bins).to_csv(out / "success_by_cos_and_norm_ratio.csv", index=False)
    # ---------------- numerical checks
    chk = pd.concat([pd.read_csv(RUNS / f"{SETNS[setname]}_{d}_checks.csv").assign(domain=d) for d in DOMS
                     if (RUNS / f"{SETNS[setname]}_{d}_checks.csv").exists()])
    chk = chk[chk.stage == 14] if "stage" in chk else chk
    ck = chk.groupby("cond")[[c for c in ("norm_err", "cos_err", "orth_err", "unit_err", "min_perp_frac") if c in chk]].agg(
        ["max", "min"])
    bf = df.groupby("cond").agg(bf16_norm_ratio_min=("bf16_norm_ratio", "min"), bf16_norm_ratio_max=("bf16_norm_ratio", "max"),
                                bf16_cos_min=("bf16_cos", "min"),
                                rel_norm_dev_max=("rel_norm", lambda v: float(np.nan)))
    ck.columns = ["|".join(c) for c in ck.columns]
    ck.join(bf, how="outer").to_csv(out / "numerical_checks.csv")
    # ---------------- case rules (primary aggregate)
    prim = CI[(CI.group == "post") & CI.scope.str.contains("PRIMARY")].set_index(["a", "b"])
    cases = {}
    if len(prim):
        ce = prim.loc[("C_nm_src_oracle", "E_cos_random")]
        cj = prim.loc[("C_nm_src_oracle", "J_cov_random")]
        ck_ = prim.loc[("C_nm_src_oracle", "K_subspace_random")]
        cases = {"C_minus_E": ce[["diff", "lo", "hi"]].to_dict(), "class": classify(ce),
                 "case_A": bool(ce["diff"] >= 0.10 and ce["lo"] > 0),
                 "case_B": bool(ce["diff"] >= 0.10 and ce["lo"] > 0 and cj["lo"] > 0 and ck_["lo"] > 0),
                 "C_minus_J": cj[["diff", "lo", "hi"]].to_dict(), "C_minus_K": ck_[["diff", "lo", "hi"]].to_dict(),
                 "C_minus_E_ci_inside_pm5": bool(ce["lo"] >= -0.05 and ce["hi"] <= 0.05)}
    (out / "cases.json").write_text(json.dumps(cases, indent=1, default=float))
    print(json.dumps(cases, indent=1, default=float))
    # ---------------- figures
    for g in ("post", "L12"):
        fig, axes = plt.subplots(3, 3, figsize=(12, 8.6), sharex=True, sharey=True)
        for r_, d in enumerate(DOMS):
            for c_, (i, j) in enumerate(PAIRS14):
                ax = axes[r_, c_]
                p = PAIR_LBL(i, j)
                x = T[(T.group == g) & (T.domain == d) & (T.pair == p)].set_index("cond")
                ys = [c for c in S14_ORDER if c in x.index]
                for yi, cnd in enumerate(ys):
                    v = x.loc[cnd]
                    ax.plot([100 * v.lo, 100 * v.hi], [yi, yi], color=FAMILY[cnd], lw=1.6, solid_capstyle="round")
                    ax.plot(100 * v.success, yi, "o", ms=4.5, color=FAMILY[cnd], mec="white", mew=0.6)
                    if cnd in ("C_nm_src_oracle", "E_cos_random", "H_flip_perp"):
                        ax.text(100 * v.hi + 2, yi, f"{100 * v.success:.0f}", va="center", fontsize=6, color=INK2)
                ax.set_yticks(range(len(ys)))
                if c_ == 0:
                    ax.set_yticklabels([S14_LBL[c] for c in ys])
                else:
                    ax.tick_params(labelleft=False)
                ax.invert_yaxis() if (r_, c_) == (0, 0) else None
                ax.set_xlim(-3, 108)
                ax.grid(axis="x", color="#ececec", lw=0.5)
                ax.set_title(f"{d} · {p}", loc="left")
                if r_ == 2:
                    ax.set_xlabel("causal success (%) · 95% world-bootstrap CI")
        fig.suptitle(f"Stage 14 cosine-matched controls ({setname}, {'post-norm' if g == 'post' else 'relative layer 12'}). "
                     "Green = real semantic deltas, orange = random ⊥ matched in norm, cosine and projection, "
                     "blue = structural variants of C, gray = controls", x=0.01, ha="left", fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save(fig, (FIG if setname == "confirm" else FIG / "explore") / f"cosine_matched_controls_{g}")
        if setname == "confirm" and g == "post":
            save_copy = RES / "stage14" / "cosine_matched_controls"
            import shutil
            for ext in (".pdf", ".png"):
                shutil.copy((FIG / f"cosine_matched_controls_{g}").with_suffix(ext), save_copy.with_suffix(ext))
    # cosine-bin figure
    B = pd.read_csv(out / "success_by_cos_and_norm_ratio.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.8), sharey=True)
    for ax, d in zip(axes, DOMS):
        x = B[(B.group == "post") & (B.domain == d) & (B.bin_type == "cos_bin")]
        order = sorted(x.bin.unique(), key=lambda s: float(s.split(",")[0].strip("(")))
        for cnd, col, ls in (("C_nm_src_oracle", SLOTS[2], "-"), ("E_cos_random", SLOTS[1], "-"),
                             ("J_cov_random", SLOTS[1], "--"), ("G_projection", SLOTS[0], "-"), ("H_flip_perp", SLOTS[0], "--")):
            y = x[x.cond == cnd].set_index("bin").reindex(order)
            ax.plot(range(len(order)), 100 * y.success, ls, color=col, marker="o", ms=3, label=S14_LBL[cnd].split(" (")[0])
        ax.set_xticks(range(len(order)), [o.replace("(", "").replace("]", "") for o in order], rotation=30)
        ax.set_title(d, loc="left")
        ax.set_xlabel("cos(δ_i, δ_j) bin (items pooled over pairs)")
        ax.grid(axis="y", color="#ececec", lw=0.5)
    axes[0].set_ylabel("causal success (%)")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, loc="lower center", ncol=5, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, (FIG if setname == "confirm" else FIG / "explore") / "cosine_bins_post")
    print(T[(T.group == "post")].pivot_table(index="cond", columns=["domain", "pair"], values="success").round(3).to_string())


# ============================================================================ Stage 16
S16_CAT = {"S0_unit": "zero target labels", "S1_wiki_rms": "zero target labels (WikiText)",
           "S2_wiki_crms": "zero target labels (WikiText)", "S3_example_norm": "zero target labels (current forward)",
           "S4_example_cnorm": "zero target labels (current forward + WikiText mean)",
           "S5_wiki_median": "zero target labels (WikiText)", "S5t_task_median": "target unlabeled calibration (in-task)",
           "S6_editor_ratio": "target-editor dependent", "S7_valscalar": "supervised validation (= C12p)",
           "S8_oracle_norm": "target counterfactual (oracle)", "C2_direct": "zero target labels (direct)",
           "C6_nm_to_native": "target-editor dependent", "N0_native": "native", "N1_native_valscalar": "native + validation",
           "N2_native_kappa": "native + training-label de-shrinkage", "N2ls_native_lsslope": "native + training-label LS slope"}
for _k in ("S1", "S2", "S3", "S4", "S5"):
    S16_CAT[[c for c in S16_CAT if c.startswith(_k + "_")][0].replace(_k + "_", _k + "k_")] = "zero target labels + source training labels (kappa)"
PRIM16 = ["L1→L3", "L1→L2", "L2→L3"]


def s16(setname):
    setup()
    import matplotlib.pyplot as plt
    out = RES / "stage16" / setname
    out.mkdir(parents=True, exist_ok=True)
    df = load(setname, 16)
    df["pair"] = [PAIR_LBL(i, j) for i, j in zip(df.src, df.tgt)]
    keys = ["group", "cond", "pair", "src", "tgt"]
    W = wmeans(df, keys)
    Wm = wmeans(df, keys, "margin_change")
    We = wmeans(df[df.eligible], keys).rename(columns={"success": "success_eligible"})
    al = df.groupby(["group", "domain", "cond", "pair"], observed=True).alpha.median()
    sel = json.loads((RES / "stage16/primary_selection.json").read_text())["primary_unlabeled_scalar"]
    rows = []
    for (g, c, p, i, j, d), x in W.groupby(["group", "cond", "pair", "src", "tgt", "domain"], observed=True):
        est, lo, hi, n = boot_mean(x)
        rows.append({"set": setname, "group": g, "domain": d, "pair": p, "src": i, "tgt": j, "cond": c,
                     "category": S16_CAT.get(c, ""), "primary_pair": p in PRIM16, "is_primary_scalar": c == sel,
                     "success": est, "lo": lo, "hi": hi, "n_worlds": n,
                     "success_eligible": We.query("group==@g and cond==@c and pair==@p and domain==@d").success_eligible.mean(),
                     "margin_change": Wm.query("group==@g and cond==@c and pair==@p and domain==@d").margin_change.mean(),
                     "alpha_median": al.get((g, d, c, p), np.nan)})
    T = pd.DataFrame(rows)
    T.to_csv(out / "unlabeled_scaling.csv", index=False)

    NAT = {"N0_native", "N1_native_valscalar", "N2_native_kappa", "N2ls_native_lsslope"}
    comps = ([("N0_native", sel), ("N1_native_valscalar", sel), ("N2_native_kappa", sel), ("S7_valscalar", sel),
              ("N1_native_valscalar", "S7_valscalar"), ("N0_native", "S7_valscalar"), (sel, "S0_unit"), (sel, "C2_direct"),
              ("S8_oracle_norm", sel), ("N1_native_valscalar", "N0_native"), ("N2_native_kappa", "N0_native")] +
             [("N1_native_valscalar", c) for c in sorted(set(T.cond)) if c.startswith("S") and c != sel])
    comps = list(dict.fromkeys(comps))
    cis = []
    scopes = ([("PRIMARY: 3 primary pairs x 3 domains x 2 sites", DOMS, ("post", "L12"))] +
              [(f"{d} | {g} | pooled primary pairs", [d], (g,)) for d in DOMS for g in ("post", "L12")])
    pair_sets = {"pooled": [(1, 3), (1, 2), (2, 3)]}
    for name, doms, groups in scopes:
        for a, b in comps:
            cells = [(g, i, j) for g in groups for (i, j) in pair_sets["pooled"]]
            r = agg_cells(W[W.domain.isin(doms)], a, b, cells, a in NAT, b in NAT)
            if r:
                cis.append({"set": setname, "scope": name, **r, "cat_a": S16_CAT.get(a, ""), "cat_b": S16_CAT.get(b, "")})
    for d in DOMS:
        for g in ("post", "L12"):
            for (i, j) in [(1, 3), (1, 2), (2, 3)]:
                for a, b in comps[:9]:
                    r = agg_cells(W[W.domain == d], a, b, [(g, i, j)], a in NAT, b in NAT)
                    if r:
                        cis.append({"set": setname, "scope": f"{d} | {g} | {PAIR_LBL(i, j)}", **r})
    CI = pd.DataFrame(cis)
    CI.to_csv(out / "unlabeled_scaling_paired_ci.csv", index=False)
    prim = CI[CI.scope.str.startswith("PRIMARY")]
    caseD = {}
    x = prim[(prim.a == "N1_native_valscalar") & (prim.b == sel)]
    if len(x):
        x = x.iloc[0]
        caseD = {"primary_scalar": sel, "N1_minus_primary": {k: float(x[k]) for k in ("diff", "lo", "hi", "n_worlds")},
                 "case_D": bool(x["hi"] <= 0.03)}
    (out / "case_D.json").write_text(json.dumps(caseD, indent=1))
    print(json.dumps(caseD, indent=1))
    # ---------------- figure: per domain x site, dots for primary pairs + native references
    order = ["C2_direct", "S0_unit", "S1_wiki_rms", "S2_wiki_crms", "S3_example_norm", "S4_example_cnorm", "S5_wiki_median",
             "S1k_wiki_rms", "S3k_example_norm", "S5k_wiki_median", "S5t_task_median", "S6_editor_ratio", "C6_nm_to_native",
             "S7_valscalar", "S8_oracle_norm"]
    pc = {"L1→L3": SLOTS[1], "L1→L2": SLOTS[0], "L2→L3": SLOTS[2]}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True, sharex=True)
    for r_, g in enumerate(("post", "L12")):
        for c_, d in enumerate(DOMS):
            ax = axes[r_, c_]
            for k, p in enumerate(PRIM16):
                x = T[(T.group == g) & (T.domain == d) & (T.pair == p)].set_index("cond")
                j = int(p[-1])
                nat = T[(T.group == g) & (T.domain == d) & (T.src == j) & (T.tgt == j)].set_index("cond")
                ys = [o for o in order if o in x.index]
                off = (k - 1) * 0.22
                ax.errorbar(100 * x.loc[ys].success, np.arange(len(ys)) + off,
                            xerr=[100 * (x.loc[ys].success - x.loc[ys].lo), 100 * (x.loc[ys].hi - x.loc[ys].success)],
                            fmt="o", ms=3.2, color=pc[p], elinewidth=0.9, label=p if (r_, c_) == (0, 0) else None)
                for nn, ls in (("N0_native", ":"), ("N1_native_valscalar", "--")):
                    if nn in nat.index:
                        ax.axvline(100 * nat.loc[nn].success, color=pc[p], ls=ls, lw=0.8)
            ax.set_yticks(range(len(ys)), [y.replace("_", " ") + (" ★" if y == sel else "") for y in ys])
            ax.set_title(f"{d} · {'post-norm' if g == 'post' else 'relative layer 12'}", loc="left")
            ax.grid(axis="x", color="#ececec", lw=0.5)
            ax.set_xlim(0, 102)
            if r_ == 1:
                ax.set_xlabel("causal success (%)")
    axes[0, 0].invert_yaxis()
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, loc="lower center", ncol=3)
    fig.suptitle(f"Stage 16 magnitude scaling of the source editor's own delta δ_i(h_i) ({setname}); dotted = native N0, "
                 f"dashed = validation-scaled native N1 at the pair's target loop (same colour); ★ = frozen primary scalar",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, (FIG if setname == "confirm" else FIG / "explore") / "scaling_comparison")
    native_audit(setname, T, out)


def agg_cells(W, a_cond, b_cond, cells, a_native=False, b_native=False):
    diffs, A, Bv = [], [], []
    for g, i, j in cells:
        ai = (j, j) if a_native else (i, j)
        bi = (j, j) if b_native else (i, j)
        a = W[(W.group == g) & (W.cond == a_cond) & (W.src == ai[0]) & (W.tgt == ai[1])].set_index(["domain", "world"]).success
        b = W[(W.group == g) & (W.cond == b_cond) & (W.src == bi[0]) & (W.tgt == bi[1])].set_index(["domain", "world"]).success
        if len(a) == 0 or len(b) == 0:
            return None
        diffs.append(a - b); A.append(a); Bv.append(b)
    dd = pd.concat(diffs, axis=1).mean(1).rename("diff").reset_index()
    est, lo, hi, n = boot_mean(dd, "diff")
    ma, mb = float(pd.concat(A, axis=1).mean(1).mean()), float(pd.concat(Bv, axis=1).mean(1).mean())
    return {"a": a_cond, "b": b_cond, "mean_a": ma, "mean_b": mb, "diff": est, "lo": lo, "hi": hi, "n_worlds": n,
            "rel": est / mb if mb else np.nan}


def native_audit(setname, T, out):
    sc = json.loads((RES / "prep/scalars.json").read_text())
    cfg2 = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text())
    lines = [f"# Native calibration audit (Stage 16, {setname})", "",
             "Native editor = v1 in-format ridge-RRR editor (rank N−1) of the target loop applied to the target state.",
             "", "| domain | site | target loop | N0 native | N1 × val-scalar (α) | N2 × κ (norm ratio) | N2ls × κ_ls | κ | κ_ls |",
             "|---|---|---|---|---|---|---|---|---|"]
    for d in DOMS:
        for g in ("post", "L12"):
            for j in (1, 2, 3):
                x = T[(T.group == g) & (T.domain == d) & (T.src == j) & (T.tgt == j)].set_index("cond").success
                site = f"it{j}_{g}"
                a1 = cfg2["alpha"].get(f"{d}|{g}|{j}|{j}|C12p_scalar_pred")
                if len(x):
                    lines.append(f"| {d} | {g} | {j} | {100 * x.get('N0_native', np.nan):.1f} | "
                                 f"{100 * x.get('N1_native_valscalar', np.nan):.1f} ({a1}) | {100 * x.get('N2_native_kappa', np.nan):.1f} | "
                                 f"{100 * x.get('N2ls_native_lsslope', np.nan):.1f} | {sc['domains'][d]['kappa'][site]:.3f} | "
                                 f"{sc['domains'][d]['kappa_ls'][site]:.3f} |")
    lines += ["", "κ = cross-fitted (5 world folds of the editor-train worlds) median ‖d‖/‖δ̂‖; κ_ls = cross-fitted least-squares "
              "slope Σ⟨δ̂,d⟩/Σ‖δ̂‖². N1 uses the v2 validation scalar (the same 48 validation worlds and the same α grid as C12p). "
              "N2/N2ls use only the training labels the native editor was already fitted on."]
    (out / "native_calibration_audit.md").write_text("\n".join(lines) + "\n")


# ============================================================================ Stage 17
M_ORDER = ["M1", "M1full", "M2", "M2full", "M3_LOLO23", "M4", "M5", "M6", "M7", "M8", "M9", "M9full", "M10", "LOLO12", "LOLO13"]


def s17(setname):
    setup()
    import matplotlib.pyplot as plt
    out = RES / "stage17" / setname
    out.mkdir(parents=True, exist_ok=True)
    df = load(setname, 17)
    W = wmeans(df, ["group", "cond", "tgt"])
    rows = []
    for (g, c, t, d), x in W.groupby(["group", "cond", "tgt", "domain"], observed=True):
        est, lo, hi, n = boot_mean(x)
        rows.append({"set": setname, "group": g, "domain": d, "method": c, "loop": t, "success": est, "lo": lo, "hi": hi,
                     "n_worlds": n})
    T = pd.DataFrame(rows)
    T.to_csv(out / "shared_editor_confirm.csv", index=False)

    def cells_diff(a, b, groups, doms, loops):
        diffs, A, B_ = [], [], []
        for g in groups:
            for t in loops:
                xa = W[(W.group == g) & (W.cond == a) & (W.tgt == t) & W.domain.isin(doms)].set_index(["domain", "world"]).success
                xb = W[(W.group == g) & (W.cond == b) & (W.tgt == t) & W.domain.isin(doms)].set_index(["domain", "world"]).success
                if len(xa) == 0 or len(xb) == 0:
                    return None
                diffs.append(xa - xb); A.append(xa); B_.append(xb)
        dd = pd.concat(diffs, axis=1).mean(1).rename("diff").reset_index()
        est, lo, hi, n = boot_mean(dd, "diff")
        return {"a": a, "b": b, "mean_a": float(pd.concat(A, axis=1).mean(1).mean()),
                "mean_b": float(pd.concat(B_, axis=1).mean(1).mean()), "diff": est, "lo": lo, "hi": hi, "n_worlds": n}

    audit = {d: json.loads((RES / f"stage17/fit_audit_{d}.json").read_text()) for d in DOMS}
    fair = [("M2", "M1", "equal rank r; equal training-state count (192 worlds x C pairs); M2 has 1/3 of M1's parameters"),
            ("M2full", "M1full", "equal unique labelled worlds (192) and equal training-state count (3 x 192 x C); 1/3 parameters"),
            ("M8", "M1", "equal total parameters (shared rank 3r vs 3 x rank r); equal training states"),
            ("M6", "M7", "equal rank 2r per applied operator; shared has 1/3 of the parameters"),
            ("M10", "M1", "shared bases + per-loop r x r cores, closed form from the M1 operators (same labels)"),
            ("M9", "M1", "naive average of the three M1 full affine operators (same labels)"),
            ("M9full", "M1full", "naive average of the M1full operators"), ("M5", "M2", "per-loop centring/RMS added to M2"),
            ("M4", "M1", "loop-1 editor + shared loops 2-3"), ("M2", "M1full", "M2 uses 1/3 of M1full's labels")]
    ci = []
    for name, groups, doms in ([("PRIMARY: loops 1-3 x 3 domains x 2 sites", ("post", "L12"), DOMS)] +
                               [(f"{d} | {g}", (g,), [d]) for d in DOMS for g in ("post", "L12")]):
        for a, b, why in fair:
            r = cells_diff(a, b, groups, doms, (1, 2, 3))
            if r:
                ci.append({"set": setname, "scope": name, "fairness": why, **r})
    CI = pd.DataFrame(ci)
    CI.to_csv(out / "shared_editor_paired_ci.csv", index=False)
    # capacity table
    cap = []
    for d in DOMS:
        a = audit[d]
        for g in ("post", "L12"):
            def pr(k):
                return a.get(f"{g}|{k}", {})
            spec = {"M1": (sum(pr(f"M1_t{t}").get("params", 0) for t in (1, 2, 3)), "3 x r", 192, "192 x C (64 worlds/loop)"),
                    "M1full": (sum(pr(f"M1full_t{t}").get("params", 0) for t in (1, 2, 3)), "3 x r", 192, "3 x 192 x C"),
                    "M2": (pr("M2").get("params"), "r", 192, "192 x C"), "M2full": (pr("M2full").get("params"), "r", 192, "3 x 192 x C"),
                    "M3_LOLO23": (pr("LOLO23").get("params"), "r", 192, "192 x C (loops 2,3)"),
                    "M4": (pr("M1_t1").get("params", 0) + pr("M4_t23").get("params", 0), "2 x r", 192, "192 x C"),
                    "M5": (pr("M5").get("params", 0) + 3 * (2048 + 1), "r", 192, "192 x C"),
                    "M6": (pr("M6").get("params"), "2r", 192, "192 x C"),
                    "M7": (sum(pr(f"M7_t{t}").get("params", 0) for t in (1, 2, 3)), "3 x 2r", 192, "192 x C"),
                    "M8": (pr("M8").get("params"), "3r", 192, "192 x C"), "M9": (pr("M9").get("params"), "<=3r (full d x d)", 192, "192 x C"),
                    "M9full": (pr("M9full").get("params"), "<=3r (full d x d)", 192, "3 x 192 x C"),
                    "M10": (pr("M10").get("params"), "shared r-dim bases", 192, "192 x C"),
                    "LOLO12": (pr("LOLO12").get("params"), "r", 192, "192 x C (loops 1,2)"),
                    "LOLO13": (pr("LOLO13").get("params"), "r", 192, "192 x C (loops 1,3)")}
            for m, (n_par, rank, uw, lab) in spec.items():
                x = T[(T.group == g) & (T.domain == d) & (T.method == m)]
                cap.append({"set": setname, "domain": d, "group": g, "method": m, "params": n_par, "rank": rank,
                            "unique_labelled_worlds": uw, "training_pairs": lab,
                            "success_mean_loops123": x.success.mean() if len(x) else np.nan,
                            "worst_loop": x.success.min() if len(x) else np.nan})
    pd.DataFrame(cap).to_csv(out / "shared_editor_capacity.csv", index=False)
    # leave-one-loop-out
    lolo = []
    held = {3: ("LOLO12", (1, 2)), 2: ("LOLO13", (1, 3)), 1: ("M3_LOLO23", (2, 3))}
    for h, (m, tr) in held.items():
        for g in ("post", "L12"):
            for d in DOMS + ["pooled"]:
                doms = DOMS if d == "pooled" else [d]
                base = {"set": setname, "held_out_loop": h, "trained_on": f"{tr}", "group": g, "domain": d}
                vals = {}
                for lab, cond in (("lolo_on_heldout", m), ("M2_in_distribution", "M2"), ("M1_loop_specific", "M1"),
                                  ("M1full", "M1full"), (f"direct_M1t{tr[0]}", f"X_M1t{tr[0]}"),
                                  (f"direct_M1t{tr[1]}", f"X_M1t{tr[1]}"), ("avg_train_operators", "AVG_train_loops")):
                    x = W[(W.group == g) & (W.cond == cond) & (W.tgt == h) & W.domain.isin(doms)]
                    vals[lab] = x.success.mean() if len(x) else np.nan
                xi = W[(W.group == g) & (W.cond == m) & W.tgt.isin(tr) & W.domain.isin(doms)]
                vals["lolo_on_training_loops"] = xi.success.mean() if len(xi) else np.nan
                r = cells_diff(m, "M2", (g,), doms, (h,))
                vals.update({"lolo_minus_M2": r["diff"], "lo": r["lo"], "hi": r["hi"], "n_worlds": r["n_worlds"]} if r else {})
                r2 = cells_diff(m, "M1", (g,), doms, (h,))
                if r2:
                    vals.update({"lolo_minus_M1": r2["diff"], "lo_M1": r2["lo"], "hi_M1": r2["hi"]})
                lolo.append({**base, **vals})
    pd.DataFrame(lolo).to_csv(out / "shared_editor_leave_one_loop_out.csv", index=False)
    prim = CI[CI.scope.str.startswith("PRIMARY")]
    caseE = {}
    x = prim[(prim.a == "M2") & (prim.b == "M1")]
    if len(x):
        x = x.iloc[0]
        caseE = {"M2_minus_M1": {k: float(x[k]) for k in ("diff", "lo", "hi", "n_worlds")},
                 "params_ratio": 1 / 3, "case_E": bool(x["lo"] >= -0.01)}
    (out / "case_E.json").write_text(json.dumps(caseE, indent=1))
    print(json.dumps(caseE, indent=1))
    print(T.pivot_table(index="method", columns=["group", "domain"], values="success").round(3).to_string())
    geometry_fig()


def geometry_fig():
    setup()
    import matplotlib.pyplot as plt
    G = {d: json.loads((RES / f"stage17/geometry_{d}.json").read_text()) for d in DOMS}
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
    pairs = ["1-2", "1-3", "2-3"]
    w = 0.13
    cols = {("weekday", "post"): SLOTS[0], ("weekday", "L12"): "#8fbdf0", ("month", "post"): SLOTS[1],
            ("month", "L12"): "#f7b48e", ("symbol", "post"): SLOTS[2], ("symbol", "L12"): "#8fdcc8"}
    for k, ((d, g), col) in enumerate(cols.items()):
        P = G[d][g]["M1full"]["pairs"]
        x = np.arange(3) + (k - 2.5) * w
        axes[0].bar(x, [P[p]["frob_cos"] for p in pairs], w, color=col, label=f"{d} {g}")
        axes[1].bar(x, [P[p]["in_mean_deg"] for p in pairs], w, color=col)
        axes[2].bar(x, [P[p]["out_mean_deg"] for p in pairs], w, color=col)
        S = G[d][g]["semantic_delta_subspace"]
        axes[3].bar(x, [float(np.mean(S[p])) for p in pairs], w, color=col)
    for ax, t in zip(axes, ["Frobenius cosine of loop operators W_s, W_t", "input subspaces: mean principal angle (°)",
                            "output subspaces: mean principal angle (°)", "training semantic-delta PCA subspaces (°)"]):
        ax.set_xticks(range(3), [f"loops {p}" for p in pairs])
        ax.set_title(t, loc="left", fontsize=7.5)
        ax.grid(axis="y", color="#ececec", lw=0.5)
    for ax in axes[1:]:
        ax.set_ylim(0, 90)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, loc="lower center", ncol=6, fontsize=6.5)
    fig.suptitle("Stage 17 operator geometry of the loop-specific v1 editors (M1full, rank N−1); 90° = orthogonal",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    save(fig, FIG / "shared_operator_geometry")
    import shutil
    for ext in (".pdf", ".png"):
        shutil.copy((FIG / "shared_operator_geometry").with_suffix(ext), (RES / "stage17/shared_operator_geometry").with_suffix(ext))


# ============================================================================ Stage 18
B_ORDER = ["C5_target_patch", "N0_native", "C2_direct", "C3_pred_transplant", "C4_src_oracle", "C7_nm_src_oracle",
           "E_cos_random", "D_random_nm", "F_wrong_attr_nm"]
B_CONTRASTS = [("C7_nm_src_oracle", "E_cos_random"), ("C3_pred_transplant", "N0_native"), ("C2_direct", "N0_native"),
               ("C7_nm_src_oracle", "C4_src_oracle"), ("C5_target_patch", "C7_nm_src_oracle"),
               ("E_cos_random", "D_random_nm"), ("C7_nm_src_oracle", "F_wrong_attr_nm")]


def s18():
    setup()
    import matplotlib.pyplot as plt
    out = RES / "stage18"
    rows, cis = [], []
    data = {}
    for ns, lab in (("bcalib", "exploration (bcalib, 100 worlds)"), ("bconfirm3", "confirmation (bconfirm3)")):
        p = out / f"runs_{ns}.parquet"
        if not p.exists():
            continue
        r = pd.read_parquet(p)
        r["domain"] = "binding"
        r["pair"] = [PAIR_LBL(i, j) for i, j in zip(r.src, r.tgt)]
        data[ns] = r
        W = wmeans(r, ["cond", "pair"])
        for (c, pr), x in W.groupby(["cond", "pair"]):
            est, lo, hi, n = boot_mean(x)
            sub = r[(r.cond == c) & (r.pair == pr)]
            rows.append({"set": lab, "ns": ns, "pair": pr, "cond": c, "success": est, "lo": lo, "hi": hi, "n_worlds": n,
                         "retain_source": sub.retain_source.mean(), "wrong_hit": sub.wrong_hit.mean(),
                         "margin_change": sub.margin_change.mean(), "rel_norm_median": sub.rel_norm.median(),
                         "cos_median": sub.cos_u.median(), "eligible_coverage": sub.groupby("item").eligible.first().mean()})
        for scope in ["pooled 3 pairs"] + sorted(W.pair.unique()):
            m = np.ones(len(W), bool) if scope.startswith("pooled") else (W.pair == scope).to_numpy()
            for a, b in B_CONTRASTS:
                cis.append({"set": lab, "ns": ns, "scope": scope, "a": a, "b": b, **contrast(W, a, b, m)})
    T = pd.DataFrame(rows)
    CI = pd.DataFrame(cis)
    T.to_csv(out / "binding_task_results.csv", index=False)
    CI.to_csv(out / "binding_task_paired_ci.csv", index=False)
    # ---------------- audit
    cal = pd.read_csv(out / "calibration_accuracy.csv")
    ps = pd.read_csv(out / "patch_screen.csv")
    ps2 = pd.read_csv(out / "patch_screen_binding_region.csv")
    rd = pd.read_csv(out / "reader_decoding.csv")
    rd2 = pd.read_csv(out / "reader_decoding_region.csv")
    L = ["# Stage 18 binding-task audit (Pilot v3)", "",
         "Task: N entities are each bound to one attribute in the context; the question names one entity (\"The selected person is "
         "{Q}.\"), and the answer is that entity's attribute. Counterfactual = the same world with Q's attribute swapped with the "
         "attribute of another entity (the two context tokens differ; the question and suffix are identical).", "",
         "## 1. Clean and counterfactual accuracy (calibration worlds, `bcalib`)", "",
         "| template | N | items | clean acc | cf acc | eligible | chance |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r.template} | {r.n} | {r.n_items} | {r.clean_acc:.3f} | {r.cf_acc:.3f} | {r.eligible:.3f} | {r.chance:.2f} |"
          for r in cal.itertuples()]
    L += ["", "Chosen: B2 (pets), N = 4 (the hardest calibrated setting with clean/cf accuracy ≥ 0.99).", "",
          "## 2. Patch screen 1: question-entity and suffix positions (replace the source state with the counterfactual state)", "",
          "| patch | scope | loop 1 | loop 2 | loop 3 |", "|---|---|---|---|---|"]
    for name, g in ps.groupby("name", sort=False):
        v = g.set_index("loop").success
        L.append(f"| {name} | {g.scope.iloc[0]} | " + " | ".join(f"{100 * v.get(t, np.nan):.1f}%" for t in (1, 2, 3)) + " |")
    L += ["", "Every single-position, multi-position and persistent patch over the question entity and the suffix leaves the "
          "answer unchanged (0% causal success, source retained ≈ 100%). Only replacing the whole post-binding span (which "
          "contains the changed context tokens) works — and that is a prefix replacement, not a local semantic write.", "",
          "## 3. Patch screen 2: the binding region (amendment, recorded in PILOT_V3_PLAN.md before any transfer run)", "",
          "| patch | lexical? | scope | loop 1 | loop 2 | loop 3 |", "|---|---|---|---|---|---|"]
    for name, g in ps2.groupby("name", sort=False):
        v = g.set_index("loop").success
        L.append(f"| {name} | {'yes' if g.lexical.iloc[0] else 'no'} | {g.scope.iloc[0]} | " +
                 " | ".join(f"{100 * v.get(t, np.nan):.2f}%" for t in (1, 2, 3)) + " |")
    L += ["", "Only positions that hold the changed attribute token itself (q_attr, and pairs containing it) mediate. All "
          "non-lexical positions (the token after the attribute, the full span without the attribute tokens, persistent "
          "patches over all later loops) give 0%. Mediator rule (non-lexical only): **no mediator → Stage 18 non-lexical "
          "test = INCONCLUSIVE** (frozen before transfer runs).", "",
          "## 4. Linear decodability of the answer (ridge readers, btrain → bcalib; chance 25%)", "",
          "Within-loop vs cross-loop accuracy of a reader trained at loop r and applied to states of loop s:", ""]
    for kind, g in rd2.groupby("kind", sort=False):
        within = g[g.reader_loop == g.state_loop].acc_src.mean()
        cross = g[g.reader_loop != g.state_loop].acc_src
        L.append(f"- `{kind}` ({'lexical' if g.lexical.iloc[0] else 'non-lexical'}): within-loop {100 * within:.1f}%, "
                 f"cross-loop {100 * cross.min():.1f}–{100 * cross.max():.1f}%")
    q = rd.groupby(["pos_offset", "is_final"]).apply(lambda g: pd.Series({
        "within": g[g.reader_loop == g.state_loop].acc_src.mean(), "cross_min": g[g.reader_loop != g.state_loop].acc_src.min(),
        "cross_max": g[g.reader_loop != g.state_loop].acc_src.max()}), include_groups=False).reset_index()
    for r in q.itertuples():
        L.append(f"- query position +{r.pos_offset}{' (final)' if r.is_final else ''}: within-loop {100 * r.within:.1f}%, "
                 f"cross-loop {100 * r.cross_min:.1f}–{100 * r.cross_max:.1f}%")
    L += ["", "The answer is linearly decodable from the question/suffix states (so the information is present), but those "
          "states are not causally sufficient (patch 0%), consistent with the answer being re-read from the context attribute tokens through attention at later positions. "
          "Decodability without causal sufficiency is exactly why a reader-based success criterion would be misleading here.",
          "", "## 5. What was run instead (labelled lexical replication, never used for Case F)", "",
          "Editors/transplants at the attribute token (q_attr) — a lexical position. Results below are a replication of the "
          "lexical codebook finding in a different template, not evidence about non-lexical binding.", ""]
    if len(T):
        for lab, g in T.groupby("set", sort=False):
            L += [f"### {lab}", "", "| condition | " + " | ".join(sorted(g.pair.unique())) + " |",
                  "|---|" + "---|" * g.pair.nunique()]
            for c in B_ORDER:
                x = g[g.cond == c].set_index("pair")
                if len(x):
                    L.append(f"| {c} | " + " | ".join(f"{100 * x.loc[p].success:.1f} [{100 * x.loc[p].lo:.1f}, {100 * x.loc[p].hi:.1f}]"
                                                    for p in sorted(g.pair.unique())) + " |")
            L.append("")
            ci = CI[(CI.set == lab) & (CI.scope == "pooled 3 pairs")]
            for r in ci.itertuples():
                L.append(f"- {r.a} − {r.b}: {100 * r.diff:+.1f} pp [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}] (n = {r.n_worlds} worlds)")
            L.append("")
    L += ["## 6. Verdict", "", "- Non-lexical context-dependent binding transfer (Case F): **INCONCLUSIVE** — no non-lexical "
          "position is a causal mediator in Ouro-1.4B for this task, so there is no local state to transfer. Simplifying the task "
          "further was not attempted (brief).",
          "- Lexical replication at the attribute token: reported under Case G (lexical-only)."]
    (out / "binding_task_audit.md").write_text("\n".join(L) + "\n")
    # ---------------- figure
    if len(T):
        sets = list(dict.fromkeys(T.set))
        fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 3.4), sharey=True, squeeze=False)
        pc = {"L1→L3": SLOTS[1], "L3→L1": SLOTS[0], "L2→L3": SLOTS[2]}
        for ax, lab in zip(axes[0], sets):
            g = T[T.set == lab]
            for k, p in enumerate(["L1→L3", "L3→L1", "L2→L3"]):
                x = g[g.pair == p].set_index("cond")
                ys = [c for c in B_ORDER if c in x.index]
                yy = np.arange(len(ys)) + (k - 1) * 0.22
                ax.errorbar(100 * x.loc[ys].success, yy, xerr=[100 * (x.loc[ys].success - x.loc[ys].lo),
                                                             100 * (x.loc[ys].hi - x.loc[ys].success)],
                            fmt="o", ms=3.4, color=pc[p], elinewidth=0.9, label=p)
            ax.set_yticks(range(len(ys)), [c.replace("_", " ") for c in ys])
            ax.set_title(lab, loc="left")
            ax.set_xlim(-2, 102)
            ax.grid(axis="x", color="#ececec", lw=0.5)
            ax.set_xlabel("causal success (%)")
        axes[0, 0].invert_yaxis()
        h, l_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, frameon=False, loc="lower center", ncol=3)
        fig.suptitle("Stage 18 binding task (B2, N = 4): LEXICAL replication at the attribute token. No non-lexical "
                     "mediator exists (patch screens), so the non-lexical test is INCONCLUSIVE", x=0.01, ha="left", fontsize=7.5)
        fig.tight_layout(rect=(0, 0.07, 1, 0.94))
        save(fig, FIG / "binding_transfer")
        import shutil
        for ext in (".pdf", ".png"):
            shutil.copy((FIG / "binding_transfer").with_suffix(ext), (out / "binding_transfer").with_suffix(ext))
    print(T.pivot_table(index="cond", columns=["ns", "pair"], values="success").round(3).to_string())


# ============================================================================ explore vs confirm consistency
def consistency():
    out = []
    for stage, f, keys in (("stage14", "cosine_matched_controls.csv", ["group", "domain", "pair", "cond"]),
                           ("stage16", "unlabeled_scaling.csv", ["group", "domain", "pair", "cond"]),
                           ("stage17", "shared_editor_confirm.csv", ["group", "domain", "method", "loop"])):
        a = pd.read_csv(RES / stage / "explore" / f)
        b = pd.read_csv(RES / stage / "confirm" / f)
        m = a.merge(b, on=keys, suffixes=("_explore", "_confirm"))
        m["abs_diff"] = (m.success_explore - m.success_confirm).abs()
        out.append({"stage": stage, "n_cells": len(m), "max_abs_diff_pp": 100 * m.abs_diff.max(),
                    "p95_abs_diff_pp": 100 * m.abs_diff.quantile(0.95), "median_abs_diff_pp": 100 * m.abs_diff.median(),
                    "worst_cell": "|".join(str(m.loc[m.abs_diff.idxmax(), k]) for k in keys)})
    pd.DataFrame(out).to_csv(RES / "explore_vs_confirm_consistency.csv", index=False)
    print(pd.DataFrame(out).round(2).to_string())


if __name__ == "__main__":
    mode = sys.argv[1]
    {"s14": lambda: s14(sys.argv[2]), "s16": lambda: s16(sys.argv[2]), "s17": lambda: s17(sys.argv[2]),
     "geom": geometry_fig, "s18": s18, "consistency": consistency}[mode]()
