"""Render the markdown tables of PILOT_V4_REPORT.md from the analysis CSVs: results/pilot_v4/{set}/report_tables.md."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SET = sys.argv[1] if len(sys.argv) > 1 else "confirm"
R = ROOT / "results/pilot_v4" / SET
OUT = []


def pct(v, lo=None, hi=None, sign=False):
    f = "{:+.1f}" if sign else "{:.1f}"
    s = f.format(100 * v)
    if lo is not None:
        s += f" [{100 * lo:.1f}, {100 * hi:.1f}]"
    return s


def num(v, lo=None, hi=None):
    s = f"{v:+.2f}"
    if lo is not None:
        s += f" [{lo:+.2f}, {hi:+.2f}]"
    return s


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def sec(name, body):
    OUT.append(f"### {name}\n\n{body}\n")


def s20():
    T = pd.read_csv(R / "stage20/radial_matched_controls.csv")
    C = pd.read_csv(R / "stage20/radial_controls_paired_ci.csv")
    conds = ["A_target", "C_nm_src", "R1_iso_dm", "R2_cov_dm", "R3_sub_dm", "R4_reflect", "R5_proj", "R6_E_rescaled",
             "E_cos_random", "J_cov_random", "K_subspace_random", "H_flip_perp"]
    for g in ("post", "L12"):
        rows = []
        for c in conds:
            row = {"condition": c}
            for view, dom in (("domain", "weekday"), ("domain", "month"), ("domain", "symbol"), ("weekday+month", None)):
                x = T[(T.metric == "success") & (T.view == view) & (T.group == g) & (T.cond == c)]
                if dom:
                    x = x[x.domain == dom]
                row[dom or "weekday+month"] = pct(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if len(x) else "–"
            rows.append(row)
        sec(f"S20 absolute success ({g})", md(pd.DataFrame(rows)))
        rows = []
        for a, b in [("C_nm_src", "R1_iso_dm"), ("C_nm_src", "R2_cov_dm"), ("C_nm_src", "R3_sub_dm"), ("C_nm_src", "R4_reflect"),
                     ("R1_iso_dm", "E_cos_random"), ("C_nm_src", "E_cos_random"), ("C_nm_src", "R5_proj"), ("C_nm_src", "R6_E_rescaled"),
                     ("C_nm_src", "H_flip_perp"), ("R2_cov_dm", "J_cov_random"), ("R3_sub_dm", "K_subspace_random"),
                     ("R6_E_rescaled", "E_cos_random")]:
            row = {"contrast": f"{a.split('_')[0]} − {b.split('_')[0]}"}
            for view, dom in (("domain", "weekday"), ("domain", "month"), ("domain", "symbol"), ("weekday+month", None)):
                x = C[(C.metric == "success") & (C.view == view) & (C.group == g) & (C.a == a) & (C.b == b)]
                if dom:
                    x = x[x.domain == dom]
                row[dom or "weekday+month"] = pct(x["diff"].iloc[0], x.lo.iloc[0], x.hi.iloc[0], True) if len(x) else "–"
            row["n worlds (pooled)"] = int(C[(C.view == "weekday+month") & (C.group == g) & (C.a == a) & (C.b == b)].n_worlds.iloc[0]) if len(
                C[(C.view == "weekday+month") & (C.group == g) & (C.a == a) & (C.b == b)]) else "–"
            rows.append(row)
        sec(f"S20 paired contrasts ({g}, pp)", md(pd.DataFrame(rows)))
        rows = []
        for (a, b) in [("C_nm_src", "R1_iso_dm"), ("R1_iso_dm", "E_cos_random"), ("C_nm_src", "R4_reflect")]:
            for dom in ("weekday", "month", "symbol"):
                x = C[(C.metric == "success") & (C.view == "domain_pair") & (C.group == g) & (C.a == a) & (C.b == b) & (C.domain == dom)]
                for _, r in x.iterrows():
                    rows.append({"contrast": f"{a.split('_')[0]} − {b.split('_')[0]}", "domain": dom, "pair": r.pair,
                                 "a": pct(r.mean_a), "b": pct(r.mean_b), "diff": pct(r["diff"], r.lo, r.hi, True)})
        sec(f"S20 per pair ({g})", md(pd.DataFrame(rows)))
    sh = pd.read_csv(R / "stage20/radial_gap_share_closed.csv")
    sec("S20 share of C−E closed by R1 ((R1−E)/(C−E), descriptive)",
        md(pd.DataFrame([{"group": r.group, "view": r.view, "share": f"{100 * r.share_closed:.1f}% [{100 * r.lo:.1f}, {100 * r.hi:.1f}]",
                          "n worlds": r.n_worlds} for _, r in sh.iterrows()])))
    # margins / retention / eligible
    rows = []
    for c in ["C_nm_src", "R1_iso_dm", "R4_reflect", "E_cos_random"]:
        row = {"condition": c}
        for m in ("retain_source", "unrelated", "margin_change", "success_eligible_only"):
            x = T[(T.metric == m) & (T.view == "weekday+month") & (T.group == "post") & (T.cond == c)]
            row[m] = (num(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if m == "margin_change" else pct(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0]))
        rows.append(row)
    sec("S20 post, weekday+month: retention, unrelated, margin change, eligible-only success", md(pd.DataFrame(rows)))
    D = pd.read_csv(R / "stage20/radial_matching_diagnostics.csv")
    D = D[D.domain.isin(["weekday", "month"]) & (D.group == "post")]
    g = D.groupby("cond")
    tab = pd.DataFrame({
        "|h+δ|/|h| (med)": g.median_post_ratio.median().map("{:.4f}".format),
        "<δ,ĥ>/|t| (med)": g.median_rad_rel.median().map("{:+.4f}".format),
        "cos(δ,t) (med)": g.median_cos_t.median().map("{:.3f}".format),
        "max err |h+δ| vs C": g.max_err_post_norm.max().map("{:.1e}".format),
        "med err <δ,h> vs C": g.median_err_dot_h.median().map("{:.1e}".format),
        "max err <δ,h> vs C": g.max_err_dot_h.max().map("{:.1e}".format),
        "max err dist to cf": g.max_err_dist_t.max().map("{:.1e}".format),
        "FP64 max dot_h err (constr.)": g.fp64_dot_h.max().map("{:.1e}".format),
        "cos(n(h+δ), n(h+t)) (med)": g.median_rn_cos_cf.median().map("{:.4f}".format),
        "|n(h+δ)−n(h)| / |n(h+t)−n(h)| (med)": g.median_rn_move.median().map("{:.3f}".format),
        "max |Δ rn_cos| vs C": g.max_err_rn_cos_cf.max().map("{:.3f}".format),
        "1−cos(BF16 δ, δ) (med)": g.median_bf16_err.median().map("{:.1e}".format),
    }).reset_index()
    sec("S20 radial geometry audit (post, weekday+month, medians over pair cells; errors relative to |h| or |t|)", md(tab))
    f = R / "stage20/r3_intersection_rank.csv"
    if f.exists():
        sec("S20 R3 intersection rank", md(pd.read_csv(f)))
    E = pd.read_csv(R / "stage20/E_success_by_radial_mismatch.csv")
    E = E[(E.group == "post")]
    sec("S20 E success by its own radial mismatch (quintiles of (|h+E|−|h+C|)/|h| and (<E,ĥ>−<C,ĥ>)/|t|)",
        md(E[["domain", "var", "bin", "median", "success", "n_runs"]].round(4)))


def s21():
    F = pd.read_csv(R / "stage21/erase_write_factorial.csv")
    F = F[F.view == "weekday+month"]
    rows = []
    for m, lab in (("success_f", "success (pp)"), ("dl_A", "Δℓ_A"), ("dl_B", "Δℓ_B"), ("margin_BA", "Δ(ℓ_B−ℓ_A)"),
                   ("retain_f", "retention (pp)"), ("hit_dt", "donor-target hit (pp)")):
        for g in ("G1", "G2", "G3"):
            x = F[(F.metric == m) & (F.mgroup == g)].set_index("term")
            sc = 100 if m in ("success_f", "retain_f", "hit_dt") else 1
            f = (lambda r: pct(r.estimate, r.lo, r.hi, True)) if sc == 100 else (lambda r: num(r.estimate, r.lo, r.hi))
            rows.append({"metric": lab, "group": g,
                         "D1 A→B": f"{sc * x.loc['D1 mean', 'estimate']:.2f}", "D2 A→C": f"{sc * x.loc['D2 mean', 'estimate']:.2f}",
                         "D3 C→B": f"{sc * x.loc['D3 mean', 'estimate']:.2f}", "D4 C→D": f"{sc * x.loc['D4 mean', 'estimate']:.2f}",
                         "same_source": f(x.loc["same_source (D2-D4)"]), "same_target": f(x.loc["same_target (D3-D4)"]),
                         "interaction": f(x.loc["interaction (D1-D2-D3+D4)"])})
    sec("S21 factorial (weekday+month, 3 pairs; cell means and world-cluster CIs)", md(pd.DataFrame(rows)))
    M = pd.read_csv(R / "stage21/donor_transition_matrix.csv")
    M = M[M.view == "weekday+month"]
    rows = []
    for cell in ["A|-", "D7|-"] + [f"D{k}|{g}" for g in ("G1", "G3") for k in range(1, 7)]:
        x = M[M.cell == cell].set_index("metric")
        if not len(x):
            continue
        rows.append({"donor|group": cell, "target B": pct(x.loc["success_f", "value"]), "source A kept": pct(x.loc["retain_f", "value"]),
                     "donor target": pct(x.loc["hit_dt", "value"]) if cell[:2] in ("D2", "D4") else "–",
                     "Δℓ_B": f"{x.loc['dl_B', 'value']:+.2f}", "Δℓ_A": f"{x.loc['dl_A', 'value']:+.2f}",
                     "Δℓ_donor-target": f"{x.loc['dl_dt', 'value']:+.2f}" if cell[:2] in ("D2", "D4") else "–"})
    sec("S21 donor × group matrix (weekday+month)", md(pd.DataFrame(rows)))
    B = pd.read_csv(R / "stage21/erase_write_factorial_by_type.csv")
    B = B[B.mgroup == "G3"]
    rows = []
    for (tau, m), x in B.groupby(["tau", "metric"]):
        x = x.set_index("term")
        sc = 100 if m == "success_f" else 1
        f = (lambda r: pct(r.estimate, r.lo, r.hi, True)) if sc == 100 else (lambda r: num(r.estimate, r.lo, r.hi))
        rows.append({"type": tau, "metric": m, "same_source": f(x.loc["same_source"]), "same_target": f(x.loc["same_target"]),
                     "interaction": f(x.loc["interaction"])})
    sec("S21 G3 factorial by transition type", md(pd.DataFrame(rows)))
    P = pd.read_csv(R / "stage21/donor_paired_ci.csv")
    P = P[P.view == "weekday+month"]
    sec("S21 donor paired contrasts (weekday+month)", md(pd.DataFrame([{"a": r.a, "b": r.b, "metric": r.metric,
        "diff": pct(r["diff"], r.lo, r.hi, True) if r.metric == "success_f" else num(r["diff"], r.lo, r.hi)} for _, r in P.iterrows()])))


def s22():
    T = pd.read_csv(R / "stage22/cross_world_composition.csv")
    T = T[T.view == "weekday+month"]
    rows = []
    for cv in sorted(T[T.loopkind == "within"].cv.unique()):
        x = T[(T.cv == cv) & (T.loopkind == "within")].set_index("metric")
        rows.append({"condition": cv, "success": pct(x.loc["success", "value"], x.loc["success", "lo"], x.loc["success", "hi"]),
                     "cos(δ,t)": f"{x.loc['cos_t', 'value']:.3f}", "|δ|/|t|−1": f"{x.loc['rel_norm_err', 'value']:+.3f}",
                     "retention": pct(x.loc["retain_source", "value"])})
    sec("S22 within-loop composition (loops 3 and 1 pooled, weekday+month)", md(pd.DataFrame(rows)))
    rows = []
    for cv in sorted(T[T.loopkind == "cross"].cv.unique()):
        x = T[(T.cv == cv) & (T.loopkind == "cross")].set_index("metric")
        rows.append({"condition": cv, "success": pct(x.loc["success", "value"], x.loc["success", "lo"], x.loc["success", "hi"]),
                     "cos(δ,t)": f"{x.loc['cos_t', 'value']:.3f}", "|δ|/|t|−1": f"{x.loc['rel_norm_err', 'value']:+.3f}"})
    sec("S22 cross-loop composition (pairs pooled, weekday+month)", md(pd.DataFrame(rows)))
    H = pd.read_csv(R / "stage22/heldout_edge_results.csv")
    rows = []
    for _, r in H[H.view.isin(["weekday+month", "weekday+month|cross", "domain"])].iterrows():
        rows.append({"view": r.view if r.view != "domain" else r.domain, "a": r.a, "b": r.b, "mean a": pct(r.mean_a), "mean b": pct(r.mean_b),
                     "diff": pct(r["diff"], r.lo, r.hi, True), "n": r.n_worlds})
    sec("S22 held-out-edge contrasts", md(pd.DataFrame(rows)))
    Dp = pd.read_csv(R / "stage22/heldout_edge_dependence.csv")
    sec("S22 dependence on intermediate adjacency / successor test edges",
        md(pd.DataFrame([{"cond": r.cv, "split": r.split, "value": r.value, "success": pct(r.success, r.lo, r.hi), "runs": r.n_runs}
                         for _, r in Dp.iterrows()])))


def s23():
    A1 = pd.read_csv(R / "stage23/subspace_geometry.csv")
    A2 = pd.read_csv(R / "stage23/subspace_dims_angles.csv")
    A3 = pd.read_csv(R / "stage23/path_integral_check.csv")
    A4 = pd.read_csv(R / "stage23/local_linear_check.csv")
    sec("S23 dimensions and principal-angle overlaps (mean cos² of principal angles)", md(A2.round(3)))
    sec("S23 energy of C and t inside each subspace", md(A1[["domain", "loop", "src", "sub", "dim", "frac_s_in", "frac_t_in", "cos_sin_tin",
                                                             "frac_s_Rprime"]].round(3)))
    sec("S23 path integral and local linear checks", md(A3.round(3)) + "\n\n" + md(A4.round(3)))
    I = pd.read_csv(R / "stage23/functional_subspace_interventions.csv")
    I = I[I.view == "weekday+month"]
    rows = []
    for c in ["F1x_keep_Rplus", "F2x_rand_Rprime", "F1_keep_in", "F2_keep_out", "F3_in_only", "F4_out_only", "F5_in_matched"]:
        row = {"intervention": c}
        for sub in ("local", "path", "emp", "shared"):
            x = I[I.cs == f"{c}|{sub}"]
            row[sub] = pct(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0]) if len(x) else "–"
        rows.append(row)
    for c in ("C_nm_src|-", "R1_iso_dm|-"):
        x = I[I.cs == c]
        rows.append({"intervention": c, "local": pct(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0]), "path": "", "emp": "", "shared": ""})
    sec("S23 interventions (weekday+month, pairs pooled, success %)", md(pd.DataFrame(rows)))
    P = pd.read_csv(R / "stage23/functional_subspace_paired_ci.csv")
    P = P[P.view == "weekday+month"]
    sec("S23 paired contrasts", md(pd.DataFrame([{"a": r.a, "b": r.b, "a mean": pct(r.mean_a), "b mean": pct(r.mean_b),
                                                  "diff": pct(r["diff"], r.lo, r.hi, True)} for _, r in P.iterrows()])))


def s24():
    T = pd.read_csv(R / "stage24/o26_conditions.csv")
    C = pd.read_csv(R / "stage24/o26_paired_ci.csv")
    rows = []
    for c in ["A_target", "C_nm_src", "C4_src_oracle", "R1_iso_dm", "R4_reflect", "E_cos_random", "H_flip_perp", "I_other_world_cm",
              "F_wrong_class_cm", "N0_native", "N1_native_val_alpha", "C3_pred_transplant", "S3_example_norm"]:
        row = {"condition": c}
        for view, dom in (("domain", "weekday"), ("domain", "month"), ("weekday+month", None)):
            x = T[(T.metric == "success") & (T.view == view) & (T.cond == c)]
            if dom:
                x = x[x.domain == dom]
            row[dom or "weekday+month"] = pct(x.value.iloc[0], x.lo.iloc[0], x.hi.iloc[0])
        rows.append(row)
    sec("S24 Ouro-2.6B absolute success (post, 3 pairs pooled)", md(pd.DataFrame(rows)))
    rows = []
    for _, r in C[C.view.isin(["domain", "weekday+month"])].iterrows():
        rows.append({"view": r.domain if r.view == "domain" else "weekday+month", "contrast": f"{r.a} − {r.b}",
                     "diff": pct(r["diff"], r.lo, r.hi, True), "n": r.n_worlds})
    sec("S24 contrasts", md(pd.DataFrame(rows)))
    rows = []
    for _, r in C[(C.view == "domain_pair") & C.a.eq("C_nm_src") & C.b.isin(["R1_iso_dm", "E_cos_random"])].iterrows():
        rows.append({"domain": r.domain, "pair": r.pair, "contrast": f"{r.a} − {r.b}", "a": pct(r.mean_a), "b": pct(r.mean_b),
                     "diff": pct(r["diff"], r.lo, r.hi, True)})
    sec("S24 per pair", md(pd.DataFrame(rows)))


if __name__ == "__main__":
    for f in (s20, s21, s22, s23, s24):
        try:
            f()
        except (FileNotFoundError, KeyError, IndexError) as e:
            OUT.append(f"### {f.__name__}: not available ({type(e).__name__}: {e})\n")
    (R / "report_tables.md").write_text(f"# Pilot v4 report tables ({SET})\n\n" + "\n".join(OUT))
    print("wrote", R / "report_tables.md", len(OUT), "sections")
