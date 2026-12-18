"""Pilot v2 Stage 8 analysis (CPU): summaries, world-cluster paired bootstrap contrasts, exploratory case
evaluation (A-D), per-world table and figures. v1 test worlds (exploratory) and v2 confirmation worlds are
always reported separately.

Outputs (results/pilot_v2/): delta_transplant_results.csv, delta_transplant_paired_ci.csv,
delta_transplant_per_world.parquet, delta_transplant_cases.csv, figures/v2/delta_transplant_heatmaps(.pdf/.png),
figures/v2/delta_transplant_decomposition(.pdf/.png)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot  # noqa: E402

S8 = ROOT / "results/pilot_v2/stage8"
OUT = ROOT / "results/pilot_v2"
FIG = ROOT / "figures/v2"
SETS = {"v1_test": "test", "v2_confirm": "confirm2"}
DOMS = ["weekday", "month", "symbol"]
METHOD_CLASS = {"C0_identity": "control", "C1_native": "supervised (target loop)", "C2_direct": "direct (no target info)",
                "C2ctr_direct_tgtcenter": "unlabeled calibration", "C2std_direct_tgtstd": "unlabeled calibration",
                "C3_pred_transplant": "direct + source-loop state of same input", "C4_oracle_src_delta": "oracle (diagnostic)",
                "C5_target_patch": "oracle (diagnostic)", "C6_nm_pred_transplant": "diagnostic (target-editor norm)",
                "C7_nm_oracle_src": "oracle (diagnostic)", "C8_random_nm": "control", "C9_wrong_world": "semantic delta, other world",
                "C10_wrong_class": "control (specificity)", "C11_class_mean": "supervised (edtrain class means)",
                "C12p_scalar_pred": "validation-calibrated scalar", "C12o_scalar_orc": "oracle + validation scalar"}
METRICS = ["success", "eligible", "local_decode_target", "target_prob", "margin", "delta_norm", "cos_native", "cos_oracle",
           "rel_l2_to_target", "retain_source", "unrelated", "alt_hit"]
CONTRASTS = [("C3_pred_transplant", "C2_direct"), ("C4_oracle_src_delta", "C3_pred_transplant"),
             ("C5_target_patch", "C4_oracle_src_delta"), ("C7_nm_oracle_src", "C4_oracle_src_delta"),
             ("C12o_scalar_orc", "C4_oracle_src_delta"), ("C6_nm_pred_transplant", "C3_pred_transplant"),
             ("C12p_scalar_pred", "C3_pred_transplant"), ("C2ctr_direct_tgtcenter", "C2_direct"),
             ("C2std_direct_tgtstd", "C2_direct"), ("C1_native", "C3_pred_transplant"), ("C1_native", "C2_direct"),
             ("C5_target_patch", "C7_nm_oracle_src"), ("C1_native", "C12p_scalar_pred")]
TARGET_ONLY = {"C0_identity", "C1_native", "C5_target_patch", "C8_random_nm"}


def load(ws):
    fs = sorted(S8.glob(f"runs_run_{SETS[ws]}_*.parquet"))
    if not fs:
        return None
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    for c in ("cond", "group", "domain", "world"):
        df[c] = df[c].astype(str)
    df["world_set"] = ws
    return df


def summarise(df):
    rows, pw = [], []
    for (d, g), x in df.groupby(["domain", "group"]):
        x = x.assign(succ=x.success.astype(float), elig_succ=np.where(x.eligible, x.success.astype(float), np.nan))
        keys = x.groupby(["cond", "src_loop", "tgt_loop"]).size().index
        # one cluster_boot call per (domain, group) with all condition columns
        piv = x.pivot_table(index="world", columns=["cond", "src_loop", "tgt_loop"], values="succ", aggfunc="mean")
        est, lo, hi = cluster_boot(piv.values, piv.index.values)
        ci = {k: (e, l, h) for k, e, l, h in zip(piv.columns, est, lo, hi)}
        agg = x.groupby(["cond", "src_loop", "tgt_loop"]).agg(
            n=("succ", "size"), n_worlds=("world", "nunique"), success_eligible=("elig_succ", "mean"),
            eligible=("eligible", "mean"), local_decode_target=("local_decode_target", "mean"), target_prob=("target_prob", "mean"),
            margin=("margin", "mean"), margin_change=("margin_change", "mean"), delta_norm=("delta_norm", "mean"),
            cos_native=("cos_native", "mean"), cos_oracle=("cos_oracle", "mean"), rel_l2_to_target=("rel_l2_to_target", "mean"),
            retain_source=("retain_source", "mean"), unrelated=("unrelated", "mean"), alt_hit=("alt_hit", "mean"),
            alpha=("alpha", "first")).reset_index()
        for _, r in agg.iterrows():
            e, l, h = ci[(r.cond, r.src_loop, r.tgt_loop)]
            rows.append(dict(world_set=df.world_set.iloc[0], domain=d, group=g, **r.to_dict(), success=e, lo=l, hi=h,
                             method_class=METHOD_CLASS.get(r.cond, "")))
        # per-world table (committed to git; the per-run files are not): every column of the results table can be
        # recomputed from it (success CI: world-cluster bootstrap over the per-world means, equal items per world)
        pwx = x.assign(elig_succ_num=np.where(x.eligible, x.success.astype(float), 0.0)).groupby(
            ["world", "cond", "src_loop", "tgt_loop"], observed=True).agg(
            n=("succ", "size"), success=("succ", "mean"), n_eligible=("eligible", "sum"), success_eligible_num=("elig_succ_num", "sum"),
            local_decode_target=("local_decode_target", "mean"), target_prob=("target_prob", "mean"), margin=("margin", "mean"),
            margin_change=("margin_change", "mean"), delta_norm=("delta_norm", "mean"), cos_native=("cos_native", "mean"),
            cos_oracle=("cos_oracle", "mean"), rel_l2_to_target=("rel_l2_to_target", "mean"), retain_source=("retain_source", "mean"),
            unrelated=("unrelated", "mean"), alt_hit=("alt_hit", "mean")).reset_index()
        pw.append(pwx.assign(world_set=df.world_set.iloc[0], domain=d, group=g))
    return pd.DataFrame(rows), pd.concat(pw, ignore_index=True)


def contrasts(df):
    rows = []
    for (d, g), x in df.groupby(["domain", "group"]):
        x = x.assign(succ=x.success.astype(float))
        tab = x.pivot_table(index=["world", "query", "src_loop", "tgt_loop"], columns="cond", values="succ", aggfunc="first")
        # target-only conditions are stored with src = tgt; broadcast them to every source of the same target
        tgt_only = x[x.cond.isin(TARGET_ONLY)].pivot_table(index=["world", "query", "tgt_loop"], columns="cond", values="succ")
        pairs = tab.reset_index()
        pairs = pairs[pairs.src_loop != pairs.tgt_loop].drop(columns=[c for c in TARGET_ONLY if c in pairs.columns])
        pairs = pairs.merge(tgt_only.reset_index(), on=["world", "query", "tgt_loop"])
        pairs["pair"] = "L" + pairs.src_loop.astype(str) + "→L" + pairs.tgt_loop.astype(str)
        for a, b in CONTRASTS:
            if a not in pairs or b not in pairs:
                continue
            diff = pairs[a] - pairs[b]
            piv = pairs.assign(diff=diff).pivot_table(index="world", columns="pair", values="diff", aggfunc="mean")
            piv["pooled_6_pairs"] = pairs.assign(diff=diff).groupby("world")["diff"].mean()
            est, lo, hi = cluster_boot(piv.values, piv.index.values)
            for k, e, l, h in zip(piv.columns, est, lo, hi):
                sub = pairs if k == "pooled_6_pairs" else pairs[pairs.pair == k]
                rows.append(dict(world_set=df.world_set.iloc[0], domain=d, group=g, pair=k, contrast=f"{a} − {b}", a=a, b=b,
                                 rate_a=sub[a].mean(), rate_b=sub[b].mean(), diff=e, lo=l, hi=h, n=len(sub),
                                 n_worlds=sub.world.nunique()))
    return pd.DataFrame(rows)


def cases(res, con):
    """Exploratory case rules (PILOT_V2_PLAN.md §6) per (world_set, domain, group, pair)."""
    out = []
    r = res.set_index(["world_set", "domain", "group", "cond", "src_loop", "tgt_loop"]).success
    c = con.set_index(["world_set", "domain", "group", "pair", "contrast"])
    for (ws, d, g, i, j), _ in res[res.src_loop != res.tgt_loop].groupby(["world_set", "domain", "group", "src_loop", "tgt_loop"]):
        pair = f"L{i}→L{j}"
        get = lambda cond, s=i: r.get((ws, d, g, cond, s, j), np.nan)
        nat, c2, c3, c4, c7, c12 = get("C1_native", j), get("C2_direct"), get("C3_pred_transplant"), get("C4_oracle_src_delta"), \
            get("C7_nm_oracle_src"), get("C12o_scalar_orc")
        c5 = get("C5_target_patch", j)
        ci = lambda a, b: c.loc[(ws, d, g, pair, f"{a} − {b}")]
        x32, x54 = ci("C3_pred_transplant", "C2_direct"), ci("C5_target_patch", "C4_oracle_src_delta")
        gap54 = c5 - c4
        out.append(dict(world_set=ws, domain=d, group=g, pair=pair, native=nat, C2=c2, C3=c3, C4=c4, C5=c5, C7=c7, C12o=c12,
                        caseA=bool(x32.lo > 0 and nat - c3 <= 0.05), caseB=bool(nat - c3 >= 0.10 and nat - c4 <= 0.05),
                        caseC=bool(x54.lo > 0 and c5 - c7 >= 0.20),
                        recovery_C7=(c7 - c4) / gap54 if gap54 >= 0.05 else np.nan,
                        recovery_C12o=(c12 - c4) / gap54 if gap54 >= 0.05 else np.nan,
                        caseD=bool(gap54 >= 0.05 and max(c7, c12) - c4 >= 0.5 * gap54),
                        # descriptive flag (not a plan rule): did direct transfer actually fail here? (native − C2 ≥ 10 pp)
                        direct_failed=bool(nat - c2 >= 0.10)))
    return pd.DataFrame(out)


LADDER = [("C2_direct", "C2 direct  δ_i(h_j)", "#f47230"), ("C3_pred_transplant", "C3 transplant  δ_i(h_i)", "#00b894"),
          ("C4_oracle_src_delta", "C4 oracle source delta", "#6a4ce2"), ("C7_nm_oracle_src", "C7 C4 norm-matched", "#ee7fac"),
          ("C5_target_patch", "C5 target full patch", "#f2a600")]


def fig_heatmaps(res, ws, group):
    import matplotlib.pyplot as plt
    P.setup()
    conds = [("C2_direct", "C1_native", "C2 direct"), ("C3_pred_transplant", "C1_native", "C3 predicted transplant"),
             ("C4_oracle_src_delta", "C5_target_patch", "C4 oracle source delta"),
             ("C7_nm_oracle_src", "C5_target_patch", "C7 norm-matched C4"), ("C12o_scalar_orc", "C12o_scalar_orc", "C12o val. scalar × C4")]
    doms = [d for d in DOMS if d in res.domain.unique()]
    fig, axes = plt.subplots(len(doms), len(conds), figsize=(2.15 * len(conds), 2.2 * len(doms)), squeeze=False)
    labs = [1, 2, 3]
    for r_, d in enumerate(doms):
        x = res[(res.world_set == ws) & (res.domain == d) & (res.group == group)]
        for c_, (cond, diag, title) in enumerate(conds):
            M = np.full((3, 3), np.nan)
            for _, z in x[x.cond == cond].iterrows():
                M[z.src_loop - 1, z.tgt_loop - 1] = z.success * 100
            for t in labs:
                dz = x[(x.cond == diag) & (x.tgt_loop == t) & (x.src_loop == t)]
                if len(dz):
                    M[t - 1, t - 1] = dz.success.iloc[0] * 100
            P.heatmap(axes[r_, c_], M, [f"L{t}" for t in labs], [f"L{t}" for t in labs], title=f"{d} · {title}",
                      xlabel="injected at loop j", ylabel="source loop i" if c_ == 0 else "")
    fig.suptitle(f"Delta transplantation, {group} sites, {ws.replace('_', ' ')} worlds: causal success (%). "
                 "Diagonal: native editor (C2, C3) or target full patch (C4, C7); C12o diagonal = scalar × target oracle.",
                 x=0.01, ha="left", fontsize=8)
    fig.tight_layout()
    P.save(fig, FIG / f"delta_transplant_heatmaps_{ws}_{group}")


def fig_decomposition(res, ws):
    import matplotlib.pyplot as plt
    P.setup()
    doms = [d for d in DOMS if d in res.domain.unique()]
    pairs = [(1, 3), (3, 1), (2, 3), (3, 2), (1, 2), (2, 1)]
    fig, axes = plt.subplots(len(doms), 2, figsize=(11, 2.5 * len(doms)), squeeze=False, sharey=True)
    w = 0.15
    for r_, d in enumerate(doms):
        for c_, g in enumerate(["post", "L12"]):
            ax = axes[r_, c_]
            x = res[(res.world_set == ws) & (res.domain == d) & (res.group == g)].set_index(["cond", "src_loop", "tgt_loop"])
            for k, (cond, lab, col) in enumerate(LADDER):
                vals, los, his = [], [], []
                for (i, j) in pairs:
                    key = (cond, j, j) if cond == "C5_target_patch" else (cond, i, j)
                    if key not in x.index:  # group not run for this world set
                        vals.append(np.nan); los.append(np.nan); his.append(np.nan)
                        continue
                    z = x.loc[key]
                    vals.append(z.success * 100); los.append(z.lo * 100); his.append(z.hi * 100)
                xs = np.arange(len(pairs)) + (k - 2) * w
                ax.bar(xs, vals, w * 0.92, color=col, label=lab, yerr=[np.subtract(vals, los), np.subtract(his, vals)],
                       error_kw=dict(lw=0.6, ecolor=P.INK2, capsize=0))
            nat = [x.loc[("C1_native", j, j)].success * 100 if ("C1_native", j, j) in x.index else np.nan for (i, j) in pairs]
            for n_, v in enumerate(nat):
                ax.plot([n_ - 0.42, n_ + 0.42], [v, v], color=P.ROLE["native"], lw=1.4, ls="--",
                        label="C1 native editor (target loop)" if n_ == 0 else None)
            ax.set_xticks(range(len(pairs)), [f"L{i}→L{j}" for i, j in pairs])
            ax.set_ylim(0, 105)
            ax.grid(axis="y")
            ax.set_title(f"{d} · {g}", loc="left")
            if c_ == 0:
                ax.set_ylabel("causal success (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Operational decomposition of direct-transfer failure ({ws.replace('_', ' ')} worlds; 95% world-cluster CIs). "
                 "C4, C5, C7 use true counterfactual states (oracle diagnostics).", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    P.save(fig, FIG / f"delta_transplant_decomposition_{ws}")


def main():
    R, C, W, K = [], [], [], []
    for ws in SETS:
        df = load(ws)
        if df is None:
            print("no runs for", ws)
            continue
        r, pw = summarise(df)
        c = contrasts(df)
        R.append(r); C.append(c); W.append(pw)
        K.append(cases(r, c))
        print(ws, "rows", len(df))
    res, con, pw, cs = (pd.concat(x, ignore_index=True) for x in (R, C, W, K))
    res.to_csv(OUT / "delta_transplant_results.csv", index=False)
    con.to_csv(OUT / "delta_transplant_paired_ci.csv", index=False)
    pw.to_parquet(OUT / "delta_transplant_per_world.parquet", compression="zstd", compression_level=9)
    cs.to_csv(OUT / "delta_transplant_cases.csv", index=False)
    for ws in res.world_set.unique():
        for g in ("post", "L12"):
            fig_heatmaps(res, ws, g)
        fig_decomposition(res, ws)
    import shutil
    main_ws = "v2_confirm" if "v2_confirm" in res.world_set.unique() else "v1_test"
    for ext in ("pdf", "png"):
        shutil.copy(FIG / f"delta_transplant_heatmaps_{main_ws}_post.{ext}", OUT / f"delta_transplant_heatmaps.{ext}")
        shutil.copy(FIG / f"delta_transplant_decomposition_{main_ws}.{ext}", OUT / f"delta_transplant_decomposition.{ext}")
    cs["caseA_where_direct_failed"] = cs.caseA & cs.direct_failed
    cs.to_csv(OUT / "delta_transplant_cases.csv", index=False)
    print(cs.groupby(["world_set", "domain", "group"])[["direct_failed", "caseA", "caseA_where_direct_failed", "caseB", "caseC", "caseD"]].sum().to_string())


if __name__ == "__main__":
    main()
