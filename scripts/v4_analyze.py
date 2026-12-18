"""Pilot v4 analysis: world-level tables, paired world-cluster bootstrap CIs (2000 resamples, seed 3101), figures.

  v4_analyze.py {explore|confirm} {s20|s21|s22|s23|s24|all}

Unit = world. Runs -> item (mean over random directions) -> world (mean over items and, for pooled rows, pairs).
Pooled domain rows use a domain-stratified bootstrap. Outputs: results/pilot_v4/{set}/..., figures/v4/[explore/]...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.codebook import CODES  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation.plotting import CONTROL, INK2, SLOTS, save, setup  # noqa: E402
from looplens.v3.stats import B, SEED, boot_mean, paired  # noqa: E402

RUNS = ROOT / "results/pilot_v4/runs"
SETS = {"explore": ("explore", "confirm3"), "confirm": ("confirm", "confirm4")}
PRIMARY = ["weekday", "month"]


def pair_lbl(i, j):
    return f"L{i}→L{j}"


def load(setname, d, stage):
    mode, ns = SETS[setname]
    tag = f"{mode}_{ns}_{d}" if stage != "s24" else f"{mode}_{'o26test' if setname == 'explore' else 'confirm4'}_{d}"
    f = RUNS / f"{tag}_{stage}_runs.parquet"
    if not f.exists():
        return None
    r = pd.read_parquet(f)
    b = pd.read_parquet(RUNS / f"{tag}_{stage}_blocks.parquet").drop(columns=["n"])
    df = r.merge(b, on="block")
    N = len(CLASSES[d])
    df["world"] = df["item"] // N
    df["domain"] = d
    df["pair"] = [pair_lbl(i, j) for i, j in zip(df.src, df.tgt)]
    return df


def wmeans(df, keys, value="success"):
    it = df.groupby(list(keys) + ["domain", "world", "item"], observed=True)[value].mean().reset_index()
    return it.groupby(list(keys) + ["domain", "world"], observed=True)[value].mean().reset_index()


def absolute(wm, keys, value="success"):
    rows = []
    for key, g in wm.groupby(list(keys), observed=True):
        key = key if isinstance(key, tuple) else (key,)
        x = g.groupby(["domain", "world"], observed=True)[value].mean().reset_index()
        est, lo, hi, n = boot_mean(x, value)
        rows.append({**dict(zip(keys, key)), value: est, "lo": lo, "hi": hi, "n_worlds": n})
    return pd.DataFrame(rows)


def contrasts(wm, cond_col, pairs_, by, value="success"):
    rows = []
    for key, g in wm.groupby(list(by), observed=True) if by else [((), wm)]:
        key = key if isinstance(key, tuple) else (key,)
        for a, b_ in pairs_:
            wa = g[g[cond_col] == a].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
            wb = g[g[cond_col] == b_].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
            if len(wa) and len(wb):
                rows.append({**dict(zip(by, key)), "a": a, "b": b_, "metric": value, **paired(wa, wb, value)})
    return pd.DataFrame(rows)


def pooled_views(wm, base_keys):
    """Return list of (label, frame) views: per domain x pair, per domain (pairs pooled), primary pooled domains."""
    out = []
    out.append(("domain_pair", wm, list(base_keys) + ["domain", "pair"]))
    x = wm.groupby(list(base_keys) + ["domain", "world"], observed=True).agg("mean", numeric_only=True).reset_index()
    out.append(("domain", x, list(base_keys) + ["domain"]))
    y = x[x.domain.isin(PRIMARY)]
    out.append(("weekday+month", y, list(base_keys)))
    return out


def outdir(setname, sub=""):
    p = ROOT / "results/pilot_v4" / setname / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def figdir(setname):
    p = ROOT / "figures/v4" / ("" if setname == "confirm" else "explore")
    p.mkdir(parents=True, exist_ok=True)
    return p


# ============================================================================= Stage 20
S20_ORDER = ["A_target", "C_nm_src", "R1_iso_dm", "R2_cov_dm", "R3_sub_dm", "R4_reflect", "R5_proj", "R6_E_rescaled",
             "E_cos_random", "J_cov_random", "K_subspace_random", "H_flip_perp"]
S20_LBL = {"A_target": "A target patch (oracle)", "C_nm_src": "C real source Δ (norm-matched)",
           "R1_iso_dm": "R1 isotropic ⊥span(h,t)", "R2_cov_dm": "R2 covariance ⊥span(h,t)",
           "R3_sub_dm": "R3 semantic subspace ∩ span(h,t)⊥", "R4_reflect": "R4 p − r (reflected residual)",
           "R5_proj": "R5 p only (no residual)", "R6_E_rescaled": "R6 E rescaled to |h+C| (aux)",
           "E_cos_random": "E isotropic (v3)", "J_cov_random": "J covariance (v3)", "K_subspace_random": "K subspace (v3)",
           "H_flip_perp": "H flipped ⊥ part (v3)"}
S20_CONTRASTS = [("C_nm_src", "R1_iso_dm"), ("C_nm_src", "R2_cov_dm"), ("C_nm_src", "R3_sub_dm"), ("C_nm_src", "R4_reflect"),
                 ("R1_iso_dm", "E_cos_random"), ("C_nm_src", "E_cos_random"), ("C_nm_src", "R5_proj"),
                 ("C_nm_src", "R6_E_rescaled"), ("C_nm_src", "H_flip_perp"), ("C_nm_src", "J_cov_random"),
                 ("C_nm_src", "K_subspace_random"), ("R2_cov_dm", "J_cov_random"), ("R3_sub_dm", "K_subspace_random"),
                 ("R6_E_rescaled", "E_cos_random")]
GEO = ["n_delta", "n_post", "rad", "cos_t", "cos_h", "dist_t", "resid", "raw_cos_cf", "rn_cos_cf", "rn_move", "rn_dist",
       "rms_ratio"]


def share_closed(wm_grp):
    """(R1 - E) / (C - E) with a paired world bootstrap of the ratio (descriptive, not a mediation fraction)."""
    p = wm_grp.pivot_table(index=["domain", "world"], columns="cond", values="success").reset_index()
    p = p.dropna(subset=["C_nm_src", "R1_iso_dm", "E_cos_random"])
    rng = np.random.default_rng(SEED)
    num = p.R1_iso_dm - p.E_cos_random
    den = p.C_nm_src - p.E_cos_random
    reps = []
    groups = [g.index.to_numpy() for _, g in p.groupby("domain")]
    for _ in range(B):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        reps.append(num[idx].mean() / den[idx].mean())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"share_closed": num.mean() / den.mean(), "lo": lo, "hi": hi, "n_worlds": len(p)}


def s20(setname):
    out = outdir(setname, "stage20")
    frames = [x for x in (load(setname, d, "s20") for d in ("weekday", "month", "symbol")) if x is not None]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.stage == 20]
    df["eligible_success"] = np.where(df.eligible, df.success, np.nan)
    # ---------- absolute success / retention / unrelated / margin (unconditional) + eligible-only
    tabs = []
    for value in ("success", "retain_source", "unrelated", "margin_change"):
        wm = wmeans(df, ["group", "cond", "pair"], value)
        for label, frame, keys in pooled_views(wm, ["group", "cond"]):
            t = absolute(frame, keys, value).rename(columns={value: "value"})
            t["metric"], t["view"] = value, label
            tabs.append(t)
    el = df[df.eligible]
    wm = wmeans(el, ["group", "cond", "pair"], "success")
    for label, frame, keys in pooled_views(wm, ["group", "cond"]):
        t = absolute(frame, keys, "success").rename(columns={"success": "value"})
        t["metric"], t["view"] = "success_eligible_only", label
        tabs.append(t)
    T = pd.concat(tabs, ignore_index=True)
    cov = df.groupby(["domain", "group", "pair"]).eligible.mean().rename("eligible_coverage").reset_index()
    T.to_csv(out / "radial_matched_controls.csv", index=False)
    cov.to_csv(out / "eligible_coverage.csv", index=False)
    # ---------- paired contrasts
    wm = wmeans(df, ["group", "cond", "pair"], "success")
    wm.to_parquet(out / "per_world_success.parquet")
    df.groupby(["domain", "group", "pair", "cond", "world", "item"], observed=True).agg(
        success=("success", "mean"), retain=("retain_source", "mean"), margin_change=("margin_change", "mean"),
        eligible=("eligible", "first")).reset_index().to_parquet(out / "per_item.parquet")
    cs = []
    for label, frame, keys in pooled_views(wm, ["group", "cond"]):
        c = contrasts(frame, "cond", S20_CONTRASTS, [k for k in keys if k != "cond"])
        c["view"] = label
        cs.append(c)
    for value in ("margin_change", "retain_source"):
        wmv = wmeans(df, ["group", "cond", "pair"], value)
        for label, frame, keys in pooled_views(wmv, ["group", "cond"]):
            c = contrasts(frame, "cond", S20_CONTRASTS[:6], [k for k in keys if k != "cond"], value)
            c["view"] = label
            cs.append(c)
    CS = pd.concat(cs, ignore_index=True)
    CS.to_csv(out / "radial_controls_paired_ci.csv", index=False)
    # share of the v3 gap closed by radial matching (descriptive)
    sh = []
    x = wm.groupby(["group", "cond", "domain", "world"]).success.mean().reset_index()
    for g in x.group.unique():
        for doms, lab in ((PRIMARY, "weekday+month"), (["weekday"], "weekday"), (["month"], "month"), (["symbol"], "symbol")):
            y = x[(x.group == g) & x.domain.isin(doms)]
            if y.cond.eq("R1_iso_dm").any() and len(y):
                sh.append({"group": g, "view": lab, **share_closed(y)})
    pd.DataFrame(sh).to_csv(out / "radial_gap_share_closed.csv", index=False)
    # ---------- matching diagnostics: geometry of the actually injected (BF16) delta, and errors vs C on the same item
    df["rel_norm"] = df.n_delta / df.n_t
    df["post_ratio"] = df.n_post / df.n_h
    df["rad_rel"] = df.rad / df.n_t
    df["dist_rel"] = df.dist_t / df.n_t
    df["resid_rel"] = df.resid / df.n_t
    keyc = ["domain", "group", "pair", "item"]
    Cref = df[df.cond == "C_nm_src"][keyc + ["n_delta", "n_post", "rad", "cos_t", "cos_h", "dist_t", "rn_cos_cf", "rn_move"]]
    m = df.merge(Cref, on=keyc, suffixes=("", "_C"))
    m["err_norm"] = (m.n_delta - m.n_delta_C).abs() / m.n_t
    m["err_post_norm"] = (m.n_post - m.n_post_C).abs() / m.n_h
    m["err_dot_h"] = (m.rad - m.rad_C).abs() / m.n_t
    m["err_cos_t"] = (m.cos_t - m.cos_t_C).abs()
    m["err_cos_h"] = (m.cos_h - m.cos_h_C).abs()
    m["err_dist_t"] = (m.dist_t - m.dist_t_C).abs() / m.n_t
    m["err_rn_cos_cf"] = (m.rn_cos_cf - m.rn_cos_cf_C).abs()
    m["err_rn_move"] = (m.rn_move - m.rn_move_C).abs()
    m["bf16_err"] = 1 - m.bf16_cos
    cols = ["rel_norm", "post_ratio", "rad_rel", "cos_t", "cos_h", "dist_rel", "resid_rel", "raw_cos_cf", "rn_cos_cf",
            "rn_move", "rn_dist", "rms_ratio", "bf16_norm_ratio", "bf16_err"]
    errs = ["err_norm", "err_post_norm", "err_dot_h", "err_cos_t", "err_cos_h", "err_dist_t", "err_rn_cos_cf", "err_rn_move"]
    g = m.groupby(["domain", "group", "pair", "cond"])
    D = pd.concat([g[cols].median().add_prefix("median_"), g[errs].median().add_prefix("median_"), g[errs].max().add_prefix("max_"),
                   g.size().rename("n_runs")], axis=1).reset_index()
    chk = pd.concat([pd.read_csv(f) for f in sorted(RUNS.glob(f"{SETS[setname][0]}_{SETS[setname][1]}_*_s20_checks.csv"))])
    fp = [c for c in chk.columns if c.startswith("fp")]
    agg = chk.groupby(["group", "src", "tgt", "cond"])[fp].max().reset_index()
    agg["pair"] = [pair_lbl(i, j) for i, j in zip(agg.src, agg.tgt)]
    D = D.merge(agg.drop(columns=["src", "tgt"]).groupby(["group", "pair", "cond"]).max().reset_index(), on=["group", "pair", "cond"], how="left")
    D.to_csv(out / "radial_matching_diagnostics.csv", index=False)
    if "k_cap" in chk:
        r3 = chk[chk.cond == "R3_sub_dm"].groupby(["group", "src", "tgt"]).agg(
            k_U=("k_U", "first"), rank_QtU=("rank_QtU", "first"), k_cap=("k_cap", "first"),
            max_v_in_S=("max_v_in_S", "max"), max_v_outside_U=("max_v_outside_U", "max")).reset_index()
        r3.to_csv(out / "r3_intersection_rank.csv", index=False)
    # ---------- E: success vs its per-item radial mismatch (does the |h+delta| / <delta,h> mismatch predict failure?)
    e = m[m.cond == "E_cos_random"].copy()
    e["d_post"] = (e.n_post - e.n_post_C) / e.n_h
    e["d_rad"] = (e.rad - e.rad_C) / e.n_t
    rows = []
    for (dom, grp), x in e.groupby(["domain", "group"]):
        for var in ("d_post", "d_rad"):
            q = pd.qcut(x[var], 5, duplicates="drop")
            for b_, y in x.groupby(q, observed=True):
                rows.append({"domain": dom, "group": grp, "var": var, "bin": str(b_), "success": y.success.mean(),
                             "n_runs": len(y), "median": y[var].median()})
    pd.DataFrame(rows).to_csv(out / "E_success_by_radial_mismatch.csv", index=False)
    # ---------- direction convergence (exploration core: 32 directions)
    conv = []
    core = df[(df.group == "post") & (df.pair == "L1→L3") & df.cond.isin(["E_cos_random", "R1_iso_dm"]) & df.domain.isin(PRIMARY)]
    if core.k.max() >= 31:
        for (dom, cond), x in core.groupby(["domain", "cond"]):
            w8 = wmeans(x[x.k < 8], ["cond"]).success.mean()
            w32 = wmeans(x, ["cond"]).success.mean()
            it = x.groupby(["item", "k"]).success.mean().unstack()
            conv.append({"domain": dom, "cond": cond, "mean_8": w8, "mean_32": w32, "diff": w8 - w32,
                         "item_sd_over_dirs": float(it.std(1).mean())})
        pd.DataFrame(conv).to_csv(out / "direction_convergence.csv", index=False)
    fig_s20(setname, T, CS)
    print(CS[(CS.view == "weekday+month") & (CS.metric == "success")][["group", "a", "b", "mean_a", "mean_b", "diff", "lo", "hi", "n_worlds"]]
          .round(4).to_string())
    print(pd.DataFrame(sh).round(3).to_string())


def fig_s20(setname, T, CS):
    import matplotlib.pyplot as plt
    setup()
    groups = [g for g in ("post", "L12") if (T.group == g).any()]
    doms = [d for d in ("weekday", "month", "symbol") if (T.domain == d).any()]
    fam = {"A_target": CONTROL, "C_nm_src": SLOTS[2], "R1_iso_dm": SLOTS[0], "R2_cov_dm": SLOTS[0], "R3_sub_dm": SLOTS[0],
           "R4_reflect": SLOTS[6], "R5_proj": SLOTS[6], "R6_E_rescaled": SLOTS[1], "E_cos_random": SLOTS[1],
           "J_cov_random": SLOTS[1], "K_subspace_random": SLOTS[1], "H_flip_perp": CONTROL}
    fig, axes = plt.subplots(len(groups), len(doms) + 1, figsize=(3.0 * (len(doms) + 1), 0.28 * 12 * len(groups) + 0.8),
                             squeeze=False, gridspec_kw={"width_ratios": [1] * len(doms) + [1.25]})
    for r_, g in enumerate(groups):
        for c_, d in enumerate(doms):
            ax = axes[r_, c_]
            x = T[(T.metric == "success") & (T.view == "domain") & (T.group == g) & (T.domain == d)].set_index("cond")
            ys = list(S20_ORDER)  # fixed rows across panels; conditions not run in a domain stay empty
            if not len(x):
                ax.text(0.5, 0.5, f"{d}: not run at this site\n(symbol is post-norm only, core conditions)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=7, color=INK2)
            for yi, cnd in enumerate(ys):
                if cnd not in x.index:
                    continue
                v = x.loc[cnd]
                ax.plot([100 * v.lo, 100 * v.hi], [yi, yi], color=fam[cnd], lw=1.6, solid_capstyle="round")
                ax.plot(100 * v.value, yi, "o", ms=4.5, color=fam[cnd], mec="white", mew=0.6)
                ax.text(min(100 * v.hi + 2, 101), yi, f"{100 * v.value:.0f}", va="center", fontsize=6, color=INK2)
            ax.set_yticks(range(len(ys)))
            ax.set_yticklabels([S20_LBL[c] for c in ys] if c_ == 0 else [])
            for yi, cnd in enumerate(ys):
                if len(x) and cnd not in x.index:
                    ax.text(1, yi, "not run", va="center", fontsize=5.5, color="#9c9c9c")
            ax.set_ylim(len(ys) - 0.5, -0.5)
            ax.set_xlim(-3, 112)
            ax.grid(axis="x", color="#ececec", lw=0.5)
            ax.set_title(f"{d} · {'post-norm' if g == 'post' else 'layer 12'} · 3 pairs pooled", loc="left")
            if r_ == len(groups) - 1:
                ax.set_xlabel("causal success (%) · 95% world CI")
        ax = axes[r_, -1]
        cc = CS[(CS.metric == "success") & (CS.view == "domain") & (CS.group == g)]
        order = [("C_nm_src", "R1_iso_dm"), ("C_nm_src", "R2_cov_dm"), ("C_nm_src", "R3_sub_dm"), ("C_nm_src", "R4_reflect"),
                 ("R1_iso_dm", "E_cos_random"), ("C_nm_src", "E_cos_random")]
        lbl = ["C − R1", "C − R2", "C − R3", "C − R4", "R1 − E", "C − E (v3 gap)"]
        for di_, d in enumerate(doms):
            for yi, (a, b_) in enumerate(order):
                v = cc[(cc.domain == d) & (cc.a == a) & (cc.b == b_)]
                if len(v):
                    v = v.iloc[0]
                    y = yi + (di_ - (len(doms) - 1) / 2) * 0.22
                    col, mk = (("#191919", "o"), ("#666666", "s"), ("#9c9c9c", "D"))[di_]
                    ax.plot([100 * v.lo, 100 * v.hi], [y, y], color=col, lw=1.6)
                    ax.plot(100 * v["diff"], y, mk, ms=4, color=col, mec="white", mew=0.5, label=d if yi == 0 else None)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(len(order)), lbl)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(axis="x", color="#ececec", lw=0.5)
        ax.set_title("paired differences (pp)", loc="left")
        ax.legend(frameon=False, loc="lower right")
        if r_ == len(groups) - 1:
            ax.set_xlabel("difference in success (pp) · 95% world CI")
    fig.suptitle(f"Stage 20 radial-matched controls ({setname}). Green = real source delta C, blue = random residual with "
                 "|δ|, ⟨δ,h⟩, ⟨δ,t⟩ matched to C, purple = C's own span(h,t) part, orange = v3 controls (radial part not matched)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, figdir(setname) / "radial_controls")
    if setname == "confirm":
        import shutil
        for ext in (".pdf", ".png"):
            shutil.copy((figdir(setname) / "radial_controls").with_suffix(ext), (outdir(setname, "stage20") / "radial_controls").with_suffix(ext))


# ============================================================================= Stage 21
DONOR_TGT = {"D1": "B", "D2": "C", "D3": "B", "D4": "D", "D5": "A", "D7": "B", "A": "B"}


def clean_logits(setname, d):
    if setname == "explore":
        z = np.load(ROOT / f"cache/pilot_v3/clean_confirm3_{d}.npz")
    else:
        z = np.load(ROOT / f"cache/pilot_v4/clean_confirm4_{d}.npz")
    return z["logits"]


def logit_frame(setname, d, stage):
    df = load(setname, d, stage)
    if df is None:
        return None
    mode, ns = SETS[setname]
    tag = f"{mode}_{ns}_{d}"
    cases = pd.read_parquet(RUNS / f"{tag}_{stage}_cases.parquet")
    z = np.load(RUNS / f"{tag}_{stage}_logits.npz")
    L = np.zeros((len(df), len(CODES)), np.float32)
    pos = pd.Series(np.arange(len(df)), index=df.run.values)
    L[pos[z["run"]].values] = z["code_logits"].astype(np.float32)
    items = pd.read_parquet(RUNS / f"{tag}_items.parquet")
    N = len(CLASSES[d])
    tab = np.asarray(items.code.tolist(), dtype=object).reshape(-1, N)  # world tables (codes of the world's items)
    tidx = np.array([[CODES.index(c) for c in row] for row in tab])
    cl = clean_logits(setname, d)[: len(items)]
    w = df.item.values // N
    Lt = np.take_along_axis(L, tidx[w], 1)
    C0 = np.take_along_axis(cl[df.item.values], tidx[w], 1)
    mu, mu0 = Lt.mean(1, keepdims=True), C0.mean(1, keepdims=True)
    df = df.merge(cases.drop(columns=[c for c in ("world", "k") if c in cases]), on="case", how="left", suffixes=("", "_case"))
    pos_in_tab = {c: i for i, c in enumerate(CODES)}
    for X in ("A", "B", "C", "D"):
        col = f"code_{X}"
        if col not in df:
            continue
        ci = df[col].map(pos_in_tab).values
        k = (tidx[w] == ci[:, None]).argmax(1)
        df[f"dl_{X}"] = (Lt[np.arange(len(df)), k] - mu[:, 0]) - (C0[np.arange(len(df)), k] - mu0[:, 0])
        df[f"hit_{X}"] = df.pred.values == ci
    return df


def s21(setname):
    out = outdir(setname, "stage21")
    frames = [x for x in (logit_frame(setname, d, "s21") for d in PRIMARY) if x is not None]
    df = pd.concat(frames, ignore_index=True)
    df["dn"] = df.donor.str.slice(0, 2).where(df.donor.str.startswith("D"), df.donor)
    df["cell"] = df.dn + "|" + df.mgroup
    df["dtX"] = df.dn.map(DONOR_TGT)
    for col in ("dl", "hit"):
        df[f"{col}_dt"] = np.nan
        for X in ("A", "B", "C", "D"):
            m = df.dtX == X
            df.loc[m, f"{col}_dt"] = df.loc[m, f"{col}_{X}"].astype(float)
    df["margin_BA"] = df.dl_B - df.dl_A
    df["src_suppression"] = -df.dl_A
    df["success_f"] = df.success.astype(float)
    df["retain_f"] = df.retain_source.astype(float)
    df["unrelated_f"] = (~(df.hit_A | df.hit_B | df.hit_dt.fillna(0).astype(bool))).astype(float)
    metrics = ["success_f", "retain_f", "hit_dt", "unrelated_f", "dl_B", "dl_A", "src_suppression", "dl_dt", "margin_BA"]
    # condition means (raw) by donor x group (x tau) with CIs
    rows = []
    for value in metrics:
        wm = wmeans(df, ["cell", "dn", "mgroup", "tau", "pair"], value)
        for label, frame, keys in pooled_views(wm, ["cell", "dn", "mgroup"]):
            t = absolute(frame, keys, value).rename(columns={value: "value"})
            t["metric"], t["view"] = value, label
            rows.append(t)
        x = wm[wm.domain.isin(PRIMARY)].groupby(["cell", "dn", "mgroup", "tau", "domain", "world"]).agg("mean", numeric_only=True).reset_index()
        t = absolute(x, ["cell", "dn", "mgroup", "tau"], value).rename(columns={value: "value"})
        t["metric"], t["view"] = value, "weekday+month_by_tau"
        rows.append(t)
    M = pd.concat(rows, ignore_index=True)
    M.to_csv(out / "donor_transition_matrix.csv", index=False)
    df.groupby(["domain", "pair", "cell", "tau", "world"], observed=True)[metrics].mean().reset_index().to_parquet(out / "per_world.parquet")
    M[M.metric.isin(["dl_B", "dl_A", "src_suppression", "dl_dt", "margin_BA"])].to_csv(out / "donor_logit_effects.csv", index=False)
    # factorial: same_source x same_target on D1-D4 per matching group; per-world contrasts, cluster bootstrap
    fac = []
    for value in metrics:
        wm = wmeans(df[df.dn.isin(["D1", "D2", "D3", "D4"])], ["dn", "mgroup", "pair"], value)
        for label, frame, keys in pooled_views(wm, ["dn", "mgroup"]):
            byk = [k for k in keys if k not in ("dn",)]
            for key, g in frame.groupby(byk, observed=True):
                key = key if isinstance(key, tuple) else (key,)
                p = g.pivot_table(index=["domain", "world"], columns="dn", values=value).dropna().reset_index()
                if not len(p):
                    continue
                terms = {"same_source (D2-D4)": p.D2 - p.D4, "same_target (D3-D4)": p.D3 - p.D4,
                         "interaction (D1-D2-D3+D4)": p.D1 - p.D2 - p.D3 + p.D4,
                         "D1 mean": p.D1, "D2 mean": p.D2, "D3 mean": p.D3, "D4 mean": p.D4}
                for name, v in terms.items():
                    est, lo, hi, n = boot_mean(pd.DataFrame({"domain": p.domain, "world": p.world, "v": v}), "v")
                    fac.append({**dict(zip(byk, key)), "metric": value, "term": name, "estimate": est, "lo": lo, "hi": hi,
                                "n_worlds": n, "view": label})
    F = pd.DataFrame(fac)
    F.to_csv(out / "erase_write_factorial.csv", index=False)
    # factorial by transition type (succ / perm / far), primary pooled
    fac = []
    for value in ("success_f", "dl_A", "dl_B", "margin_BA"):
        wm = wmeans(df[df.dn.isin(["D1", "D2", "D3", "D4"])], ["dn", "mgroup", "tau"], value)
        wm = wm[wm.domain.isin(PRIMARY)]
        for (mg, tau), g in wm.groupby(["mgroup", "tau"]):
            p = g.pivot_table(index=["domain", "world"], columns="dn", values=value).dropna().reset_index()
            for name, v in {"same_source": p.D2 - p.D4, "same_target": p.D3 - p.D4, "interaction": p.D1 - p.D2 - p.D3 + p.D4}.items():
                est, lo, hi, n = boot_mean(pd.DataFrame({"domain": p.domain, "world": p.world, "v": v}), "v")
                fac.append({"mgroup": mg, "tau": tau, "metric": value, "term": name, "estimate": est, "lo": lo, "hi": hi, "n_worlds": n})
    pd.DataFrame(fac).to_csv(out / "erase_write_factorial_by_type.csv", index=False)
    # D1 vs D7 (same transition, independent world vs own world) and D1 vs D6 random
    cs = []
    for value in ("success_f", "margin_BA"):
        wm = wmeans(df, ["cell", "pair"], value)
        for label, frame, keys in pooled_views(wm, ["cell"]):
            c = contrasts(frame, "cell", [("D7|-", "D1|G3"), ("D1|G3", "D6|G3"), ("D3|G3", "D6|G3"), ("D2|G3", "D6|G3"), ("D4|G3", "D6|G3"),
                                          ("D5|G3", "D6|G3"), ("D1|G2", "D6|G2"), ("D3|G2", "D6|G2"), ("D1|G1", "D3|G1"),
                                          ("D1|G3", "D3|G3"), ("D2|G3", "D4|G3")],
                          [k for k in keys if k != "cell"], value)
            c["view"] = label
            cs.append(c)
    pd.concat(cs).to_csv(out / "donor_paired_ci.csv", index=False)
    fig_s21(setname, M, F)
    print(F[(F.view == "weekday+month") & F.metric.isin(["success_f", "dl_A", "dl_B", "margin_BA"])]
          [["mgroup", "metric", "term", "estimate", "lo", "hi"]].round(3).to_string())


def fig_s21(setname, M, F):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0))
    pv = F[F.view == "weekday+month"]
    for ax, (value, lab) in zip(axes, (("success_f", "target success (%)"), ("dl_B", "Δ centred logit of target B"),
                                       ("dl_A", "Δ centred logit of source A"), ("margin_BA", "Δ (logit B − logit A)"))):
        for gi, mg in enumerate(("G1", "G2", "G3")):
            x = pv[(pv.metric == value) & (pv.mgroup == mg)].set_index("term")
            if not len(x):
                continue
            sc = 100 if value == "success_f" else 1
            for ss, ls in ((0, "--"), (1, "-")):
                y = [x.loc[f"D{4 if ss == 0 else 2} mean", "estimate"], x.loc[f"D{3 if ss == 0 else 1} mean", "estimate"]]
                ax.plot([0, 1], [sc * y[0], sc * y[1]], ls, color=SLOTS[gi], marker="o", ms=3.5, lw=1.6,
                        label=f"{mg} · same source={'yes' if ss else 'no'}")
        ax.set_xticks([0, 1], ["different target", "same target"])
        ax.set_title(lab, loc="left")
        ax.grid(axis="y", color="#ececec", lw=0.5)
        ax.axhline(0, color=INK2, lw=0.5)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, frameon=False, fontsize=6.5)
    fig.suptitle(f"Stage 21 erase/write factorial ({setname}; weekday+month, 3 pairs). G1 = norm only, G2 = v3 C projection on t, "
                 "G3 = span(h,t) double matching; donor deltas from independent edtrain worlds", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    save(fig, figdir(setname) / "erase_write_interactions")
    # transition specificity heatmap: donors x metrics per group
    from looplens.evaluation.plotting import heatmap
    donors = ["A", "D7", "D1", "D2", "D3", "D4", "D5", "D6"]
    mets = [("success_f", "B (target)"), ("retain_f", "A (source)"), ("hit_dt", "donor's own target"),
            ("unrelated_f", "other code")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    x = M[(M.view == "weekday+month")]
    for ax, mg in zip(axes, ("G1", "G2", "G3")):
        mat = np.full((len(donors), len(mets)), np.nan)
        for r_, dn in enumerate(donors):
            for c_, (mt, _) in enumerate(mets):
                cell = dn + "|" + (mg if dn not in ("A", "D7") else "-")
                v = x[(x.cell == cell) & (x.metric == mt)]
                if len(v) and not (mt == "hit_dt" and dn not in ("D2", "D4")):
                    mat[r_, c_] = 100 * v.value.iloc[0]
        heatmap(ax, mat, donors, [m[1] for m in mets], title=f"{mg}", xlabel="predicted code", ylabel="")
        ax.set_aspect("auto")
        ax.tick_params(axis="x", labelrotation=25)
        ax.set_yticks(range(len(donors)), ["A target patch", "D7 own-world A→B (=C)", "D1 A→B", "D2 A→C", "D3 C→B", "D4 C→D",
                                           "D5 B→A", "D6 random"])
    fig.suptitle(f"Stage 21 transition specificity ({setname}): % of runs whose prediction is the target code B, the source "
                 "code A, the donor's own target code (D2: C, D4: D; – where it coincides with A or B), or another code", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, figdir(setname) / "transition_specificity")


# ============================================================================= Stage 22
def s22(setname):
    out = outdir(setname, "stage22")
    frames = [x for x in (logit_frame(setname, d, "s22") for d in PRIMARY) if x is not None]
    df = pd.concat(frames, ignore_index=True)
    df["cv"] = df.cond + "|" + df.variant
    df["rel_norm_err"] = df.n_delta / df.n_t - 1
    df["loopkind"] = np.where(df.src == df.tgt, "within", "cross")
    rows = []
    for value in ("success", "cos_t", "rel_norm_err", "margin_change", "retain_source"):
        wm = wmeans(df, ["cv", "cond", "variant", "loopkind", "pair"], value)
        for label, frame, keys in pooled_views(wm, ["cv", "cond", "variant", "loopkind"]):
            t = absolute(frame, keys, value).rename(columns={value: "value"})
            t["metric"], t["view"] = value, label
            rows.append(t)
    Tb = pd.concat(rows, ignore_index=True)
    Tb.to_csv(out / "cross_world_composition.csv", index=False)
    df.groupby(["domain", "pair", "cv", "world"], observed=True)[["success", "cos_t", "rel_norm_err", "margin_change"]].mean().reset_index().to_parquet(out / "per_world.parquet")
    # held-out contrasts (within-loop)
    W = df[df.loopkind == "within"]
    wm = wmeans(W, ["cv", "pair"], "success")
    cs = []
    con = [("T3_two_edge|raw", "T6_random_edges|raw"), ("T3_two_edge|raw", "T7_inconsistent|raw"),
           ("T2_same_edge|raw", "T3_two_edge|raw"), ("T3_two_edge|raw", "T4_three_edge|raw"),
           ("T5_prototype|raw", "T3_two_edge|raw"), ("T8_potentials|raw", "T3_two_edge|raw"),
           ("T3_two_edge|nm", "T6_random_edges|nm"), ("T3_two_edge|nm", "T7_inconsistent|nm"), ("T2_same_edge|nm", "T3_two_edge|nm"),
           ("T1_target|raw", "T3_two_edge|raw")]
    for label, frame, keys in pooled_views(wm, ["cv"]):
        c = contrasts(frame, "cv", con, [k for k in keys if k != "cv"])
        c["view"] = label
        cs.append(c)
    X = df[df.loopkind == "cross"]
    wmx = wmeans(X, ["cv", "pair"], "success")
    for label, frame, keys in pooled_views(wmx, ["cv"]):
        c = contrasts(frame, "cv", [("XT3_two_edge|train_scale", "XT3_two_edge|raw"), ("XT3_two_edge|oracle_nm", "XT3_two_edge|train_scale"),
                                    ("XT3_two_edge|s3_scale", "XT3_two_edge|train_scale"),
                                    ("XT2_same_edge|train_scale", "XT3_two_edge|train_scale")], [k for k in keys if k != "cv"])
        c["view"] = label + "|cross"
        cs.append(c)
    H = pd.concat(cs, ignore_index=True)
    # dependence on intermediate class (adjacent to A or B) and on successor vs non-successor test edges
    dep = []
    t3 = W[W.cv.isin(["T3_two_edge|raw", "T3_two_edge|nm", "T2_same_edge|raw", "T5_prototype|raw"])].copy()
    t3["mid_adjacent"] = False
    for d in PRIMARY:
        cls = CLASSES[d]
        n = len(cls)
        sel = t3.domain == d
        dist = lambda a, b: min((cls.index(b) - cls.index(a)) % n, (cls.index(a) - cls.index(b)) % n)  # noqa: E731
        t3.loc[sel, "mid_adjacent"] = np.array([dist(a, c) == 1 or dist(c, b) == 1 for a, b, c in zip(t3[sel].A, t3[sel].B, t3[sel].C)], bool)
    for (cv, split_col), _ in [((c, s), None) for c in t3.cv.unique() for s in ("mid_adjacent", "is_successor")]:
        x = t3[t3.cv == cv]
        for val, y in x.groupby(split_col):
            wmv = wmeans(y, ["cv"])
            est, lo, hi, nw = boot_mean(wmv[wmv.domain.isin(PRIMARY)].groupby(["domain", "world"]).success.mean().reset_index())
            dep.append({"cv": cv, "split": split_col, "value": bool(val), "success": est, "lo": lo, "hi": hi, "n_worlds": nw,
                        "n_runs": len(y)})
    H.to_csv(out / "heldout_edge_results.csv", index=False)
    pd.DataFrame(dep).to_csv(out / "heldout_edge_dependence.csv", index=False)
    fig_s22(setname, Tb)
    print(H[H.view.isin(["weekday+month", "weekday+month|cross"])][["a", "b", "mean_a", "mean_b", "diff", "lo", "hi", "n_worlds"]].round(3).to_string())


def fig_s22(setname, Tb):
    import matplotlib.pyplot as plt
    setup()
    x = Tb[(Tb.view == "weekday+month") & (Tb.loopkind == "within")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    ax = axes[0]
    for vi, var in enumerate(("raw", "nm")):
        ys = [x[(x.metric == "success") & (x.cv == f"{c}|{var}")] for c in ("T2_same_edge", "T3_two_edge", "T4_three_edge")]
        ax.errorbar([1, 2, 3], [100 * y.value.iloc[0] for y in ys],
                    yerr=[[100 * (y.value.iloc[0] - y.lo.iloc[0]) for y in ys], [100 * (y.hi.iloc[0] - y.value.iloc[0]) for y in ys]],
                    color=SLOTS[vi], marker="o", ms=4, lw=1.6, capsize=0, label=f"{var} edges")
    for ci, (c, lab) in enumerate((("T6_random_edges", "random 2 edges"), ("T7_inconsistent", "inconsistent path"))):
        y = x[(x.metric == "success") & (x.cv == f"{c}|raw")]
        ax.axhline(100 * y.value.iloc[0], color=[CONTROL, "#191919"][ci], lw=1, ls=["--", ":"][ci], label=f"{lab} (raw)")
    ax.set_xticks([1, 2, 3], ["1 edge (T2, the held-out\nedge itself: oracle)", "2 edges (T3)", "3 edges (T4)"])
    ax.set_ylabel("success on held-out edge (%)")
    ax.set_title("path length (within-loop, loops 3 and 1)", loc="left")
    ax.set_ylim(-2, 102)
    ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.02, 0.66))
    ax.grid(axis="y", color="#ececec", lw=0.5)
    for ax, metric, lab in ((axes[1], "success", "success (%)"), (axes[2], "cos_t", "cos(δ, true held-out δ)")):
        conds = ["T1_target", "T2_same_edge", "T3_two_edge", "T4_three_edge", "T5_prototype", "T8_potentials", "T7_inconsistent", "T6_random_edges"]
        for vi, var in enumerate(("raw", "nm")):
            for yi, c in enumerate(conds):
                y = x[(x.metric == metric) & (x.cv == f"{c}|{var}")]
                if not len(y):
                    continue
                sc = 100 if metric == "success" else 1
                yy = yi + (vi - 0.5) * 0.3
                ax.plot([sc * y.lo.iloc[0], sc * y.hi.iloc[0]], [yy, yy], color=SLOTS[vi], lw=1.6)
                ax.plot(sc * y.value.iloc[0], yy, "o", color=SLOTS[vi], ms=3.5, mec="white", mew=0.5, label=var if yi == 1 else None)
        ax.set_yticks(range(len(conds)), [c.split("_", 1)[0] + " " + c.split("_", 1)[1].replace("_", " ") for c in conds])
        ax.set_ylim(len(conds) - 0.5, -0.5)
        ax.set_title(lab, loc="left")
        ax.grid(axis="x", color="#ececec", lw=0.5)
    axes[1].legend(frameon=False)
    fig.suptitle(f"Stage 22 cross-world composition on held-out class edges ({setname}; weekday+month; deltas from independent "
                 "edtrain worlds, never from the recipient world)", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, figdir(setname) / "composition_by_path_length")


# ============================================================================= Stage 23
def s23(setname):
    out = outdir(setname, "stage23")
    mode, ns = SETS[setname]
    frames, subs = [], []
    for d in PRIMARY:
        f = RUNS / f"{mode}_{ns}_{d}_s23_runs.parquet"
        if not f.exists():
            continue
        r = pd.read_parquet(f).merge(pd.read_parquet(RUNS / f"{mode}_{ns}_{d}_s23_blocks.parquet").drop(columns=["n"]), on="block")
        r["world"] = r.item // len(CLASSES[d])
        r["domain"] = d
        r["pair"] = [pair_lbl(i, j) for i, j in zip(r.src, r.tgt)]
        frames.append(r)
        s = pd.read_parquet(RUNS / f"{mode}_{ns}_{d}_s23_subspace.parquet")
        subs.append(s)
    df = pd.concat(frames, ignore_index=True)
    S = pd.concat(subs, ignore_index=True)
    df["cs"] = df.cond + "|" + df["sub"]
    # analysis table: dims, fractions, principal angles, first-order checks
    it = S[S.kind.isna()] if "kind" in S else S
    pr = S[S.kind == "pair"]
    A1 = pr.groupby(["domain", "loop", "src", "sub"]).agg(dim=("dim", "median"), dim_Rprime=("dim_Rprime", "median"),
                                                          frac_s_in=("frac_s_in", "mean"), frac_t_in=("frac_t_in", "mean"),
                                                          cos_sin_tin=("cos_sin_tin", "mean"), frac_s_Rprime=("frac_s_Rprime", "mean"),
                                                          n_items=("item", "size")).reset_index()
    A1["frac_s_out"] = 1 - A1.frac_s_in
    A2 = it.groupby(["domain", "loop"]).agg(rank_local=("rank_local", "median"), k_path=("k_path", "median"),
                                            k_emp=("k_emp", "first"), k_shared=("k_shared", "first"),
                                            pc_local_path=("pc_local_path", "mean"), pc_local_emp=("pc_local_emp", "mean"),
                                            pc_path_emp=("pc_path_emp", "mean"), pc_path_shared=("pc_path_shared", "mean"),
                                            pc_local_shared=("pc_local_shared", "mean")).reset_index()
    it = it.copy()
    it["dm_path"] = it.margin_t1 - it.margin_t0
    fo = []
    for (d, j), g in it.groupby(["domain", "loop"]):
        fo.append({"domain": d, "loop": j, "corr_ig_vs_actual": np.corrcoef(g.ig_path_t, g.dm_path)[0, 1],
                   "median_ig_over_actual": float(np.median(g.ig_path_t / g.dm_path)),
                   "corr_local_linear_vs_actual": np.corrcoef(g.g_t_local, g.dm_path)[0, 1],
                   "median_local_linear_over_actual": float(np.median(g.g_t_local / g.dm_path))})
    A3 = pd.DataFrame(fo)
    # first-order prediction for C (local gradient . s) vs actual margin change of the C run
    c = df[df.cond == "C_nm_src"][["domain", "item", "src", "tgt", "margin_change"]]
    p = pr[pr["sub"] == "local"][["domain", "item", "src", "loop", "g_s_local"]].rename(columns={"loop": "tgt"})
    m = c.merge(p, on=["domain", "item", "src", "tgt"])
    A4 = m.groupby(["domain", "src", "tgt"]).apply(lambda g: pd.Series({"corr_gs_vs_actual_C": np.corrcoef(g.g_s_local, g.margin_change)[0, 1],
                                                                        "median_ratio": float(np.median(g.g_s_local / g.margin_change))}),
                                                   include_groups=False).reset_index()
    with open(out / "functional_subspace_analysis.csv", "w") as fh:
        for name, t in (("subspace_geometry_per_pair", A1), ("dimensions_and_principal_angles", A2),
                        ("path_integral_vs_actual_margin", A3), ("local_linear_prediction_for_C", A4)):
            fh.write(f"# {name}\n")
            t.to_csv(fh, index=False)
    A1.to_csv(out / "subspace_geometry.csv", index=False)
    A2.to_csv(out / "subspace_dims_angles.csv", index=False)
    A3.to_csv(out / "path_integral_check.csv", index=False)
    A4.to_csv(out / "local_linear_check.csv", index=False)
    # interventions
    rows = []
    wm = wmeans(df, ["cs", "cond", "sub", "pair"], "success")
    for label, frame, keys in pooled_views(wm, ["cs", "cond", "sub"]):
        t = absolute(frame, keys).rename(columns={"success": "value"})
        t["view"] = label
        rows.append(t)
    I = pd.concat(rows, ignore_index=True)
    wm.to_parquet(out / "per_world_success.parquet")
    S.to_parquet(out / "per_item_subspace.parquet")
    con = []
    for sub in ("local", "path", "emp", "shared"):
        con += [(f"F1x_keep_Rplus|{sub}", "R1_iso_dm|-"), (f"C_nm_src|-", f"F2x_rand_Rprime|{sub}"),
                (f"F1_keep_in|{sub}", f"F2_keep_out|{sub}"), (f"C_nm_src|-", f"F1_keep_in|{sub}"),
                (f"F3_in_only|{sub}", f"F4_out_only|{sub}"), (f"F5_in_matched|{sub}", "R1_iso_dm|-")]
    cs = []
    for label, frame, keys in pooled_views(wm, ["cs"]):
        c = contrasts(frame, "cs", con, [k for k in keys if k != "cs"])
        c["view"] = label
        cs.append(c)
    CI = pd.concat(cs, ignore_index=True)
    I.to_csv(out / "functional_subspace_interventions.csv", index=False)
    CI.to_csv(out / "functional_subspace_paired_ci.csv", index=False)
    fig_s23(setname, I, A1, A2)
    print(A2.round(3).to_string())
    print(A1[A1["sub"].isin(["local", "path", "emp", "shared"])].round(3).to_string())
    print(CI[CI.view == "weekday+month"][["a", "b", "mean_a", "mean_b", "diff", "lo", "hi"]].round(3).to_string())


def fig_s23(setname, I, A1, A2):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    x = I[I.view == "weekday+month"]
    conds = ["F1x_keep_Rplus", "F2x_rand_Rprime", "F1_keep_in", "F2_keep_out", "F3_in_only", "F4_out_only", "F5_in_matched"]
    lbl = {"F1x_keep_Rplus": "F1x keep span(R,h,t), rest random", "F2x_rand_Rprime": "F2x randomise R ⊖ span(h,t)",
           "F1_keep_in": "F1 keep in-R, rest random", "F2_keep_out": "F2 keep out-of-R, in-R random", "F3_in_only": "F3 in-R part only",
           "F4_out_only": "F4 out-of-R part only", "F5_in_matched": "F5 in-R matched (norm, cos t), rest random"}
    subs = ["local", "path", "emp", "shared"]
    scol = {"local": SLOTS[0], "path": SLOTS[1], "emp": SLOTS[6], "shared": SLOTS[3]}
    for si, sub in enumerate(subs):
        for yi, c in enumerate(conds):
            y = x[x.cs == f"{c}|{sub}"]
            if not len(y):
                continue
            yy = yi + (si - 1.5) * 0.18
            ax.plot([100 * y.lo.iloc[0], 100 * y.hi.iloc[0]], [yy, yy], color=scol[sub], lw=1.5)
            ax.plot(100 * y.value.iloc[0], yy, "o", ms=3.5, color=scol[sub], mec="white", mew=0.5, label=sub if yi == 0 else None)
    for c, col, lab in (("C_nm_src|-", "#191919", "C (unmodified)"), ("R1_iso_dm|-", CONTROL, "R1")):
        y = x[x.cs == c]
        if len(y):
            ax.axvline(100 * y.value.iloc[0], color=col, lw=1, ls="--", label=lab)
    ax.set_yticks(range(len(conds)), [lbl[c] for c in conds])
    ax.set_ylim(len(conds) - 0.5, -0.5)
    ax.set_xlabel("causal success (%) · 95% world CI")
    ax.legend(frameon=False, fontsize=6.5, ncol=6, loc="upper center", bbox_to_anchor=(0.45, -0.17))
    ax.grid(axis="x", color="#ececec", lw=0.5)
    ax.set_title("interventions on C (weekday+month, pairs pooled)", loc="left")
    ax = axes[1]
    y = A1.groupby("sub")[["frac_s_in", "frac_t_in"]].mean().reindex(subs)
    ax.bar(np.arange(4) - 0.18, 100 * y.frac_s_in, 0.34, color=[scol[x] for x in subs], label="share of |C|² in R")
    ax.bar(np.arange(4) + 0.18, 100 * y.frac_t_in, 0.34, color=CONTROL, label="share of |t|² in R (gray)")
    dims = A1.groupby("sub").dim.median().reindex(subs)
    for xi, sub in enumerate(subs):
        ax.text(xi - 0.18, 100 * y.frac_s_in[sub] + 1, f"{100 * y.frac_s_in[sub]:.0f}", ha="center", fontsize=6, color=INK2)
        ax.text(xi + 0.18, 100 * y.frac_t_in[sub] + 1, f"{100 * y.frac_t_in[sub]:.0f}", ha="center", fontsize=6, color=INK2)
    ax.set_xticks(range(4), [f"{s}\nmed. dim {dims[s]:.0f}" for s in subs], fontsize=6.5)
    ax.set_ylabel("% of squared norm")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.set_title("energy inside each subspace (colored = C, gray = t)", loc="left")
    ax.grid(axis="y", color="#ececec", lw=0.5)
    fig.suptitle(f"Stage 23 readout-relevant subspaces ({setname}). local = margin gradients at h; path = gradients along h + τt "
                 "(oracle); emp = training-delta PCA; shared = path gradients pooled on independent edtrain worlds",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    save(fig, figdir(setname) / "local_vs_path_jacobian")


# ============================================================================= Stage 24
S24_CONTRASTS = [("C_nm_src", "E_cos_random"), ("C_nm_src", "R1_iso_dm"), ("C_nm_src", "H_flip_perp"), ("C_nm_src", "R4_reflect"),
                 ("R1_iso_dm", "E_cos_random"), ("I_other_world_cm", "F_wrong_class_cm"), ("N1_native_val_alpha", "S3_example_norm"),
                 ("N0_native", "S3_example_norm"), ("N1_native_val_alpha", "N0_native")]


def s24(setname):
    out = outdir(setname, "stage24")
    df = pd.concat([x for x in (load(setname, d, "s24") for d in PRIMARY) if x is not None], ignore_index=True)
    rows = []
    for value in ("success", "retain_source", "margin_change"):
        wm = wmeans(df, ["cond", "pair"], value)
        for label, frame, keys in pooled_views(wm, ["cond"]):
            t = absolute(frame, keys, value).rename(columns={value: "value"})
            t["metric"], t["view"] = value, label
            rows.append(t)
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(out / "o26_conditions.csv", index=False)
    wm = wmeans(df, ["cond", "pair"], "success")
    wm.to_parquet(out / "per_world_success.parquet")
    cs = []
    for label, frame, keys in pooled_views(wm, ["cond"]):
        c = contrasts(frame, "cond", S24_CONTRASTS, [k for k in keys if k != "cond"])
        c["view"] = label
        cs.append(c)
    CS = pd.concat(cs, ignore_index=True)
    CS.to_csv(out / "o26_paired_ci.csv", index=False)
    print(CS[CS.view.isin(["weekday+month", "domain"])][["view", "domain", "a", "b", "mean_a", "mean_b", "diff", "lo", "hi", "n_worlds"]].round(4).to_string())
    # 1.4B vs 2.6B figure (if the 1.4B Stage 20 table exists for this set)
    f14 = ROOT / "results/pilot_v4" / setname / "stage20/radial_matched_controls.csv"
    if f14.exists():
        import matplotlib.pyplot as plt
        setup()
        t14 = pd.read_csv(f14)
        t14 = t14[(t14.metric == "success") & (t14.view == "domain") & (t14.group == "post") & t14.domain.isin(PRIMARY)]
        t26 = T[(T.metric == "success") & (T.view == "domain")]
        conds = ["A_target", "C_nm_src", "R1_iso_dm", "R4_reflect", "E_cos_random", "H_flip_perp"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
        for ax, d in zip(axes, PRIMARY):
            for mi, (t, lab) in enumerate(((t14, "Ouro-1.4B"), (t26, "Ouro-2.6B"))):
                x = t[t.domain == d].set_index("cond")
                for yi, c in enumerate(conds):
                    if c not in x.index:
                        continue
                    v = x.loc[c]
                    yy = yi + (mi - 0.5) * 0.3
                    ax.plot([100 * v.lo, 100 * v.hi], [yy, yy], color=SLOTS[mi], lw=1.6)
                    ax.plot(100 * v.value, yy, "o", ms=4, color=SLOTS[mi], mec="white", mew=0.5, label=lab if yi == 0 else None)
            ax.set_yticks(range(len(conds)), [S20_LBL[c] for c in conds])
            ax.set_ylim(len(conds) - 0.5, -0.5)
            ax.set_title(f"{d} · post-norm · 3 pairs pooled", loc="left")
            ax.set_xlabel("causal success (%) · 95% world CI")
            ax.grid(axis="x", color="#ececec", lw=0.5)
        axes[0].legend(frameon=False, fontsize=6.5)
        fig.suptitle(f"Ouro-1.4B vs Ouro-2.6B ({setname}; same worlds and constructions; reported separately, same model family)",
                     x=0.01, ha="left", fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, figdir(setname) / "ouro14_vs_ouro26")


def consistency(setname):
    """Recompute key point estimates from the raw run files with an independent minimal code path and compare
    with the CSV tables (|diff| must be < 1e-9)."""
    rows = []
    out = outdir(setname)

    def simple(df, a, b):
        x = (df.groupby(["cond", "domain", "pair", "world", "item"]).success.mean().groupby(["cond", "domain", "pair", "world"]).mean()
             .groupby(["cond", "domain", "world"]).mean().unstack(0))
        return float((x[a] - x[b]).mean())

    df = pd.concat([load(setname, d, "s20") for d in PRIMARY])
    df = df[(df.stage == 20) & (df.group == "post")]
    t = pd.read_csv(out / "stage20/radial_controls_paired_ci.csv")
    for a, b in (("C_nm_src", "R1_iso_dm"), ("R1_iso_dm", "E_cos_random"), ("C_nm_src", "E_cos_random")):
        v = t[(t.view == "weekday+month") & (t.group == "post") & (t.a == a) & (t.b == b) & (t.metric == "success")]["diff"].iloc[0]
        rows.append({"table": "stage20", "contrast": f"{a}-{b}", "csv": v, "recomputed": simple(df, a, b)})
    for st, path, a, b, col in (("s24", "stage24/o26_paired_ci.csv", "C_nm_src", "R1_iso_dm", "cond"),):
        df = pd.concat([load(setname, d, st) for d in PRIMARY])
        t = pd.read_csv(out / path)
        v = t[(t.view == "weekday+month") & (t.a == a) & (t.b == b)]["diff"].iloc[0]
        rows.append({"table": st, "contrast": f"{a}-{b}", "csv": v, "recomputed": simple(df, a, b)})
    R = pd.DataFrame(rows)
    R["abs_diff"] = (R.csv - R.recomputed).abs()
    R.to_csv(out / "table_recompute_consistency.csv", index=False)
    print(R.to_string())
    assert (R.abs_diff < 1e-9).all()


if __name__ == "__main__":
    setname, what = sys.argv[1], sys.argv[2]
    for st in (["s20", "s21", "s22", "s23", "s24"] if what == "all" else what.split(",")):
        print("=====", st, flush=True)
        globals()[st](setname)
