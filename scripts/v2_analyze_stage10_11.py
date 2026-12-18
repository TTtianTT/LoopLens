"""Pilot v2 analysis for Stage 10 (layerwise dynamics) and Stage 11 (Jacobian), CPU only.

Stage 10 -> figures/v2/layerwise_norms, layerwise_update_cosine, semantic_delta_angles (+ copies in results/pilot_v2/stage10),
            results/pilot_v2/stage10/loop1_specialization.md, loop1_gap_by_layer.csv
Stage 11 -> results/pilot_v2/stage11/jacobian_results.csv, jacobian_summary.md, figures/v2/jacobian_dose_response,
            gradient_alignment
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot  # noqa: E402

S10 = ROOT / "results/pilot_v2/stage10"
S11 = ROOT / "results/pilot_v2/stage11"
FIG = ROOT / "figures/v2"
LOOPC = {1: "#9cc8f7", 2: "#4a92e6", 3: "#1a5cb0", 4: "#0a2a57"}  # ordered loops: one-hue ramp, light -> dark
PAIRC = {(1, 2): P.SLOTS[1], (1, 3): P.SLOTS[3], (1, 4): P.SLOTS[4], (2, 3): P.SLOTS[0], (2, 4): P.SLOTS[2], (3, 4): P.SLOTS[5]}
CORPORA = [("wikitext", "16 sampled tokens/doc", "WikiText"), ("weekday", "P1", "weekday P1"), ("weekday", "P2", "weekday P2"),
           ("month", "P1", "month P1"), ("symbol", "P1", "symbol P1")]


def copy(stem, dst):
    for ext in ("pdf", "png"):
        shutil.copy(FIG / f"{stem}.{ext}", dst / f"{stem}.{ext}")


def stage10():
    import matplotlib.pyplot as plt
    d = pd.read_csv(S10 / "layerwise_dynamics.csv")
    P.setup()
    # ---- norms
    fig, axes = plt.subplots(3, len(CORPORA), figsize=(2.6 * len(CORPORA), 6.6), squeeze=False)
    for c, (corp, pos, lab) in enumerate(CORPORA):
        x = d[(d.corpus == corp) & (d.position == pos)]
        for r, (m, yl) in enumerate([("state_norm", "‖h‖ (layer output; 0 = loop input)"), ("upd_norm", "‖Δ‖ block update"),
                                     ("upd_rel", "‖Δ‖ / ‖h_in‖")]):
            ax = axes[r, c]
            for t in (1, 2, 3, 4):
                z = x[(x.metric == m) & (x.t == t)].sort_values("layer")
                ax.plot(z.layer, z.value, color=LOOPC[t], lw=1.5, label=f"loop {t}")
                if m == "state_norm":
                    bn = x[(x.metric == "boundary_norm_post") & (x.t == t)].value
                    ax.scatter([24.6], bn, color=LOOPC[t], s=12, marker="D", zorder=3)
            ax.set_yscale("log" if m != "upd_rel" else "linear")
            ax.grid(axis="y")
            ax.set_xlabel("layer within loop")
            if c == 0:
                ax.set_ylabel(yl)
            if r == 0:
                ax.set_title(lab, loc="left")
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    fig.suptitle("Layerwise norms per loop (◆ = post-norm state after the shared loop-boundary RMSNorm; layer 24 = pre-norm). "
                 "Loop 1 starts from the token embedding.", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout()
    P.save(fig, FIG / "layerwise_norms")
    copy("layerwise_norms", S10)
    # ---- update cosine across loops (same layer)
    fig, axes = plt.subplots(3, len(CORPORA), figsize=(2.6 * len(CORPORA), 6.6), squeeze=False, sharey="row")
    for c, (corp, pos, lab) in enumerate(CORPORA):
        x = d[(d.corpus == corp) & (d.position == pos)]
        for r, (m, yl) in enumerate([("upd_cos_ctr", "cos(Δ_t, Δ_t′), centred"), ("upd_cos_unit_ctr", "cos, unit-norm Δ, centred"),
                                     ("state_cos_ctr", "cos(h_t, h_t′), centred")]):
            ax = axes[r, c]
            for (a, b), col in PAIRC.items():
                z = x[(x.metric == m) & (x.t == a) & (x.t2 == b)].sort_values("layer")
                ax.plot(z.layer, z.value, color=col, lw=1.4, ls="--" if a == 1 else "-", label=f"loop {a} vs {b}")
            ax.set_ylim(-0.15, 1.0)
            ax.grid(axis="y")
            ax.set_xlabel("layer within loop")
            if c == 0:
                ax.set_ylabel(yl)
            if r == 0:
                ax.set_title(lab, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=6, fontsize=7)
    fig.suptitle("Same-layer similarity across loops, same token (dashed = pairs involving loop 1)", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    P.save(fig, FIG / "layerwise_update_cosine")
    copy("layerwise_update_cosine", S10)
    # ---- semantic subspace angles
    sem = [c for c in CORPORA if c[0] != "wikitext"]
    fig, axes = plt.subplots(2, len(sem), figsize=(2.7 * len(sem), 4.6), squeeze=False, sharey=True)
    for c, (corp, pos, lab) in enumerate(sem):
        x = d[(d.corpus == corp) & (d.position == pos)]
        for r, (m, yl) in enumerate([("class_center_angle", "class-centre subspace\nmean principal angle (°)"),
                                     ("cf_delta_angle", "counterfactual-delta subspace\nmean principal angle (°)")]):
            ax = axes[r, c]
            for (a, b), col in PAIRC.items():
                z = x[(x.metric == m) & (x.t == a) & (x.t2 == b)].sort_values("layer")
                ax.plot(z.layer, z.value, color=col, lw=1.4, ls="--" if a == 1 else "-", label=f"loop {a} vs {b}")
            ax.set_ylim(0, 90)
            ax.grid(axis="y")
            ax.set_xlabel("layer within loop (0 = loop input)")
            if c == 0:
                ax.set_ylabel(yl)
            if r == 0:
                ax.set_title(lab, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=6, fontsize=7)
    fig.suptitle("Semantic subspaces across loops at the same layer (Stage-1 sentences, train+val)", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    P.save(fig, FIG / "semantic_delta_angles")
    copy("semantic_delta_angles", S10)
    # ---- loop-1 specialisation index per layer: mean over (2,3),(2,4),(3,4) minus mean over (1,2),(1,3),(1,4)
    rows = []
    allc = [(c, p_, c if c == "wikitext" and False else (f"{c} {p_}" if c != "wikitext" else "WikiText"))
            for c, p_ in d[["corpus", "position"]].drop_duplicates().itertuples(index=False)]
    for (corp, pos, lab) in allc:
        x = d[(d.corpus == corp) & (d.position == pos)]
        for m in ["upd_cos_raw", "upd_cos_ctr", "upd_cos_unit_ctr", "upd_cka", "state_cos_raw", "state_cos_ctr", "state_cos_rms_ctr",
                  "state_cka", "class_center_angle", "cf_delta_angle"]:
            z = x[x.metric == m]
            if z.empty:
                continue
            for l_, g in z.groupby("layer"):
                late = g[(g.t > 1)].value.mean()
                l1 = g[(g.t == 1)].value.mean()
                adj = g[((g.t == 1) & (g.t2 == 2))].value.mean(), g[((g.t == 2) & (g.t2 == 3))].value.mean(), \
                    g[((g.t == 3) & (g.t2 == 4))].value.mean()
                sgn = -1.0 if m.endswith("angle") else 1.0  # angles: positive gap = loop-1 pairs more different
                rows.append(dict(corpus=lab, metric=m, layer=l_, mean_pairs_2to4=late, mean_pairs_with_loop1=l1,
                                 loop1_gap=sgn * (late - l1), adj12=adj[0], adj23=adj[1], adj34=adj[2],
                                 # graded-convergence check: is the 1→2 step larger than expected from the 2→3 / 3→4 steps?
                                 step_ratio=sgn * (adj[1] - adj[0]) / (sgn * (adj[2] - adj[1])) if abs(adj[2] - adj[1]) > 1e-3 else np.nan))
    G = pd.DataFrame(rows)
    G.to_csv(S10 / "loop1_gap_by_layer.csv", index=False)
    write_loop1_md(d, G)


def write_loop1_md(d, G):
    L = []
    w = lambda s="": L.append(s)
    w("# Loop-1 specialisation (Stage 10, exploratory)")
    w()
    w("Same input and token at every unrolled position; per-layer statistics in `layerwise_dynamics.csv`. "
      "`loop1_gap` = mean similarity among loop pairs (2,3),(2,4),(3,4) − mean similarity of the pairs involving loop 1 "
      "(for angles the sign is reversed: positive = loop 1 more different). Block updates and the loop-boundary RMSNorm are separate.")
    w()
    for m, title in [("upd_cos_ctr", "Same-layer update cosine (centred)"), ("upd_cos_unit_ctr", "Same-layer update cosine (unit-norm updates, centred)"),
                     ("state_cos_ctr", "Same-layer state cosine (centred)"), ("state_cos_rms_ctr", "Same-layer state cosine (RMS-normalised, centred)")]:
        w(f"## {title}")
        w()
        w("| corpus | layers 1–3 gap | layers 4–12 gap | layers 13–24 gap | layer of max gap | adj. pairs at layer 12: 1–2 / 2–3 / 3–4 | step ratio (2–3 − 1–2)/(3–4 − 2–3), median over layers 4–24 |")
        w("|---|---|---|---|---|---|---|")
        for corp in G.corpus.unique():
            g = G[(G.corpus == corp) & (G.metric == m)]
            if g.empty:
                continue
            lo = g[g.layer.between(1, 3)].loop1_gap.mean()
            mid = g[g.layer.between(4, 12)].loop1_gap.mean()
            hi = g[g.layer.between(13, 24)].loop1_gap.mean()
            mx = int(g.loc[g.loop1_gap.idxmax()].layer)
            r12 = g[g.layer == 12].iloc[0]
            sr = g[g.layer.between(4, 24)].step_ratio.median()
            w(f"| {corp} | {lo:.2f} | {mid:.2f} | {hi:.2f} | {mx} | {r12.adj12:.2f} / {r12.adj23:.2f} / {r12.adj34:.2f} | {sr:.1f} |")
        w()
    w("## Boundary (loop-final RMSNorm) and norms")
    w()
    w("| corpus | loop | ‖h‖ loop input | ‖h‖ layer 24 (pre-norm) | ‖h‖ post-norm | cos(pre, post) | cos(pre, post) centred |")
    w("|---|---|---|---|---|---|---|")
    allc = [(c, p_, f"{c} {p_}" if c != "wikitext" else "WikiText")
            for c, p_ in d[["corpus", "position"]].drop_duplicates().itertuples(index=False)]
    for (corp, pos, lab) in allc:
        x = d[(d.corpus == corp) & (d.position == pos)]
        for t in (1, 2, 3, 4):
            g = lambda m, l=None: x[(x.metric == m) & (x.t == t) & ((x.layer == l) if l is not None else True)].value.iloc[0]
            w(f"| {lab} | {t} | {g('state_norm', 0):.1f} | {g('boundary_norm_pre'):.1f} | {g('boundary_norm_post'):.1f} | "
              f"{g('boundary_cos_pre_post'):.3f} | {g('boundary_cos_pre_post_ctr'):.3f} |")
    w()
    w("## Early-layer norm reset in loops 2–4")
    w()
    w("Loops 2–4 receive the post-norm state (‖h‖ ≈ 17–45) and their first four layers shrink it 4–8× while keeping its "
      "direction largely (cos(h_in, h_out) per layer 0.6–0.9): by layer 4 all loops sit at a similar scale (‖h‖ ≈ 2–9). "
      "Loop 1 starts from the embedding (‖h‖ ≈ 1) and only grows. The early-layer loop-1 dissimilarity is therefore largely "
      "a different starting point and an opposite-sign norm trajectory, not a different computation established by the "
      "same layers.")
    w()
    w("| corpus | loop | ‖h‖ layer 0 | ‖h‖ layer 4 | ratio | cos(h_in, h_out), layers 1 / 2 / 3 / 4 |")
    w("|---|---|---|---|---|---|")
    for (corp, pos, lab) in allc:
        x = d[(d.corpus == corp) & (d.position == pos)]
        for t in (1, 2, 3, 4):
            v = lambda m, l: x[(x.metric == m) & (x.t == t) & (x.layer == l)].value.iloc[0]
            w(f"| {lab} | {t} | {v('state_norm', 0):.1f} | {v('state_norm', 4):.1f} | {v('state_norm', 4) / v('state_norm', 0):.2f} | "
              + " / ".join(f"{v('cos_in_out', l):.2f}" for l in (1, 2, 3, 4)) + " |")
    w()
    w("## Effective rank (entropy of centred singular-value spectrum) and top-1 energy")
    w()
    w("| corpus | loop | state eff. rank, layers 0 / 1 / 3 / 12 / 24 | RMS-normalised state eff. rank 0 / 1 / 12 | unit-update eff. rank 1 / 3 / 12 / 24 | state top-1 energy, layers 1 / 12 |")
    w("|---|---|---|---|---|---|")
    for (corp, pos, lab) in allc:
        x = d[(d.corpus == corp) & (d.position == pos)]
        for t in (1, 2, 3, 4):
            v = lambda m, l: x[(x.metric == m) & (x.t == t) & (x.layer == l)].value.iloc[0]
            w(f"| {lab} | {t} | " + " / ".join(f"{v('state_effrank_ctr', l):.0f}" for l in (0, 1, 3, 12, 24)) + " | "
              + " / ".join(f"{v('state_effrank_rms_ctr', l):.0f}" for l in (0, 1, 12)) + " | "
              + " / ".join(f"{v('upd_effrank_unit_ctr', l):.0f}" for l in (1, 3, 12, 24)) + " | "
              + " / ".join(f"{v('state_top1energy_ctr', l):.2f}" for l in (1, 12)) + " |")
    w()
    w("## Semantic subspaces (mean principal angle, degrees; Stage-1 sentences)")
    w()
    w("| corpus | metric | layer 0 (loop input): 1–2 / 2–3 / 3–4 | layer 12: 1–2 / 2–3 / 3–4 | layer 24: 1–2 / 2–3 / 3–4 |")
    w("|---|---|---|---|---|")
    for corp in [c for c in G.corpus.unique() if c != "WikiText"]:
        for m in ("class_center_angle", "cf_delta_angle"):
            g = G[(G.corpus == corp) & (G.metric == m)].set_index("layer")
            if g.empty:
                continue
            f = lambda l: f"{g.loc[l].adj12:.0f} / {g.loc[l].adj23:.0f} / {g.loc[l].adj34:.0f}"
            w(f"| {corp} | {m} | {f(0)} | {f(12)} | {f(24)} |")
    w()
    (S10 / "loop1_specialization.md").write_text("\n".join(L) + "\n")


def stage11():
    import matplotlib.pyplot as plt
    J = pd.read_parquet(S11 / "jacobian_persample.parquet")
    ig = J[J.alpha == -1.0]
    J = J[J.alpha >= 0]
    rows = []
    for (d, i, j, dl, a), g in J[J.alpha > 0].groupby(["domain", "src_loop", "tgt_loop", "delta", "alpha"]):
        pr, ac = g.dm_pred.values, g.dm_actual.values
        rows.append(dict(domain=d, src_loop=i, tgt_loop=j, delta=dl, alpha=a, n=len(g), success=g.success.mean(),
                         g_norm=g.g_norm.mean(), delta_norm=g.delta_norm.mean(), g_dot_delta=g.g_dot_delta.mean(),
                         cos_g_delta=g.cos_g_delta.mean(), dm_actual=ac.mean(), dm_pred=pr.mean(),
                         pearson=pearsonr(pr, ac)[0] if np.std(pr) > 0 and np.std(ac) > 0 else np.nan,
                         spearman=spearmanr(pr, ac)[0] if np.std(pr) > 0 and np.std(ac) > 0 else np.nan,
                         sign_acc=float((np.sign(pr) == np.sign(ac)).mean()),
                         median_ratio_actual_over_pred=float(np.median(ac / np.where(np.abs(pr) > 1e-6, pr, np.nan)))))
    R = pd.DataFrame(rows)
    a1 = J[J.alpha == 1.0].merge(ig[["domain", "src_loop", "tgt_loop", "delta", "world", "query", "ig_pred"]],
                                on=["domain", "src_loop", "tgt_loop", "delta", "world", "query"], how="left")
    igr = []
    for (d, dl), g in a1.dropna(subset=["ig_pred_y" if "ig_pred_y" in a1 else "ig_pred"]).groupby(["domain", "delta"]):
        col = "ig_pred_y" if "ig_pred_y" in g else "ig_pred"
        igr.append(dict(domain=d, delta=dl, n=len(g), pearson_ig=pearsonr(g[col], g.dm_actual)[0],
                        pearson_first_order=pearsonr(g.dm_pred, g.dm_actual)[0],
                        median_ratio_ig=float(np.median(g.dm_actual / g[col])), median_ratio_first=float(np.median(g.dm_actual / g.dm_pred))))
    IG = pd.DataFrame(igr)
    # does cos(g, delta) explain success beyond ||delta|| ? (alpha = 1, pooled over delta types and pairs)
    from numpy.linalg import lstsq
    expl = []
    for d, g in a1.groupby("domain"):
        g = g[g.delta != "random_nm"]
        y = g.success.astype(float).values
        X0 = np.c_[np.ones(len(g)), np.log(g.delta_norm.values)]
        X1 = np.c_[X0, g.cos_g_delta.values]
        X2 = np.c_[np.ones(len(g)), g.g_dot_delta.values]
        r2 = lambda X: 1 - ((y - X @ lstsq(X, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        # partial Spearman of success with cos given log norm (rank residualisation)
        from scipy.stats import rankdata
        rk = lambda v: rankdata(v)
        res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
        pc = spearmanr(res(rk(g.cos_g_delta.values), rk(np.log(g.delta_norm.values))), res(rk(y), rk(np.log(g.delta_norm.values))))[0]
        dm = g.dm_actual.values
        pc_m = spearmanr(res(rk(g.cos_g_delta.values), rk(np.log(g.delta_norm.values))), res(rk(dm), rk(np.log(g.delta_norm.values))))[0]
        expl.append(dict(domain=d, n=len(g), R2_success_lognorm=r2(X0), R2_success_lognorm_plus_cos=r2(X1),
                         R2_success_gdotdelta=r2(X2), partial_spearman_success_cos_given_norm=pc,
                         partial_spearman_dm_cos_given_norm=pc_m))
    EX = pd.DataFrame(expl)
    R.to_csv(S11 / "jacobian_results.csv", index=False)
    IG.to_csv(S11 / "jacobian_integrated_gradients.csv", index=False)
    EX.to_csv(S11 / "jacobian_explanatory_power.csv", index=False)
    checks = pd.read_csv(S11 / "jacobian_checks.csv")
    # ---- figures
    P.setup()
    DC = {"native": P.ROLE["native"], "direct": P.ROLE["direct"], "src_pred": "#00b894", "src_oracle": "#6a4ce2",
          "tgt_oracle": "#f2a600", "src_oracle_nm": "#ee7fac", "random_nm": P.CONTROL}
    DL = {"native": "native δ_j(h_j)", "direct": "direct δ_i(h_j)", "src_pred": "source predicted δ_i(h_i)",
          "src_oracle": "source oracle h_i′−h_i", "tgt_oracle": "target oracle h_j′−h_j", "src_oracle_nm": "source oracle, norm-matched",
          "random_nm": "random, norm-matched"}
    doms = sorted(R.domain.unique(), key=lambda s: ["weekday", "month"].index(s) if s in ("weekday", "month") else 9)
    pairs = [(1, 3), (3, 1), (2, 3)]
    fig, axes = plt.subplots(2 * len(doms), 3, figsize=(10.5, 3.0 * 2 * len(doms)), squeeze=False)
    for r_, d in enumerate(doms):
        for c_, (i, j) in enumerate(pairs):
            x = J[(J.domain == d) & (J.src_loop == i) & (J.tgt_loop == j)]
            ax, ax2 = axes[2 * r_, c_], axes[2 * r_ + 1, c_]
            for dl, col in DC.items():
                g = x[x.delta == dl].groupby("alpha").agg(s=("success", "mean"), a=("dm_actual", "mean"), p=("dm_pred", "mean")).reset_index()
                g.loc[g.alpha == 0, "s"] = 0.0
                ax.plot(g.alpha, g.s * 100, color=col, lw=1.4, marker="o", ms=2.5, label=DL[dl])
                ax2.plot(g.alpha, g.a, color=col, lw=1.4, marker="o", ms=2.5)
                ax2.plot(g.alpha, g.p, color=col, lw=0.9, ls=":")
            ax.set_title(f"{d} · L{i}→L{j} · causal success", loc="left")
            ax2.set_title(f"{d} · L{i}→L{j} · Δ margin", loc="left")
            ax.set_ylim(-3, 103); ax.grid(axis="y"); ax2.grid(axis="y")
            ax.set_xlabel("α"); ax2.set_xlabel("α")
            if c_ == 0:
                ax.set_ylabel("% success"); ax2.set_ylabel("logit margin change")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, fontsize=7)
    fig.suptitle("Dose-response of h_j + α·δ at the target loop's post-norm query state (FP32; 96 jacdiag worlds). "
                 "Δ-margin rows: actual change (solid) vs first-order prediction α·g·δ (dotted).", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    P.save(fig, FIG / "jacobian_dose_response")
    copy("jacobian_dose_response", S11)
    fig, axes = plt.subplots(len(doms), 2, figsize=(10.5, 3.3 * len(doms)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1.15]))
    for r_, d in enumerate(doms):
        ax = axes[r_, 0]
        x = a1[a1.domain == d]
        for dl, col in DC.items():
            g = x[x.delta == dl]
            ax.scatter(g.dm_pred, g.dm_actual, s=4, color=col, alpha=0.35, label=DL[dl], edgecolors="none")
        xl = np.nanpercentile(np.abs(x.dm_pred), 99.5) * 1.1
        yl = np.nanpercentile(np.abs(x.dm_actual), 99.5) * 1.1
        ax.plot([-xl, xl], [-xl, xl], color=P.INK2, lw=0.8, ls="--", label="actual = predicted")
        ax.set_xlim(-xl, xl); ax.set_ylim(-yl, yl); ax.grid(axis="y")
        ax.set_xlabel("first-order prediction g·δ (note x-range)"); ax.set_ylabel("actual Δ margin")
        ax.set_title(f"{d} · first-order vs actual, α = 1", loc="left")
        ax = axes[r_, 1]
        m = x.groupby("delta").agg(c=("cos_g_delta", "mean"), s=("success", "mean")).reindex(list(DC))
        ax.barh(range(len(m)), m.c, color=[DC[k] for k in m.index], height=0.7)
        for k, (cv, sv) in enumerate(zip(m.c, m.s)):
            ax.text(max(cv, 0) + 0.0005, k, f"success {sv * 100:.0f}%", va="center", fontsize=6.5, color=P.INK2)
        ax.set_yticks(range(len(m)), [DL[k] for k in m.index])
        ax.axvline(0, color=P.AXIS, lw=0.8)
        ax.set_xlim(min(0, m.c.min()) - 0.002, m.c.max() * 1.6)
        ax.set_xlabel("mean cos(g_j, δ)")
        ax.set_title(f"{d} · alignment with the downstream gradient", loc="left")
    fig.tight_layout()
    P.save(fig, FIG / "gradient_alignment")
    copy("gradient_alignment", S11)
    write_jac_md(R, IG, EX, checks)


def write_jac_md(R, IG, EX, checks):
    L = []
    w = lambda s="": L.append(s)
    w("# Stage 11 — Jacobian and actual causal response (exploratory, mechanism diagnostic only)")
    w()
    w("m(h) = logit(target code) − logit(source code) at the answer position; g_j = ∂m/∂h_j at the target loop's post-norm query "
      "state, by autograd through the real remaining computation (FP32 copy, frozen parameters). Gradients and test labels are "
      "diagnostics only, never a method.")
    w()
    w("## Checks")
    w()
    w("| domain | check | value |")
    w("|---|---|---|")
    for _, r in checks.iterrows():
        w(f"| {r.domain} | {r.check} | {r.value:.4g} |")
    w()
    w("## α = 1: gradient alignment and first-order accuracy (per delta type, mean over pairs L1→L3, L3→L1, L2→L3)")
    w()
    w("| domain | delta | success | ‖g‖ | ‖δ‖ | g·δ | cos(g,δ) | actual Δm | predicted Δm | Pearson | Spearman | sign acc. |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    a1 = R[R.alpha == 1.0].groupby(["domain", "delta"]).mean(numeric_only=True).reset_index()
    for _, r in a1.iterrows():
        w(f"| {r.domain} | {r.delta} | {r.success * 100:.1f}% | {r.g_norm:.2f} | {r.delta_norm:.1f} | {r.g_dot_delta:.2f} | {r.cos_g_delta:.3f} | "
          f"{r.dm_actual:.2f} | {r.dm_pred:.2f} | {r.pearson:.2f} | {r.spearman:.2f} | {r.sign_acc:.2f} |")
    w()
    w("## First-order accuracy vs α (pooled over pairs and delta types)")
    w()
    w("| domain | α | Pearson (pred, actual) | sign accuracy | median actual / predicted |")
    w("|---|---|---|---|---|")
    for (d, a), g in R.groupby(["domain", "alpha"]):
        w(f"| {d} | {a} | {g.pearson.mean():.2f} | {g.sign_acc.mean():.2f} | {g.median_ratio_actual_over_pred.median():.2f} |")
    w()
    w("## Integrated gradients (worlds 0–15, α = 1, 8 midpoints) vs first order")
    w()
    w("| domain | delta | n | Pearson IG | Pearson first-order | median actual/IG | median actual/first-order |")
    w("|---|---|---|---|---|---|---|")
    for _, r in IG.iterrows():
        w(f"| {r.domain} | {r.delta} | {r.n} | {r.pearson_ig:.2f} | {r.pearson_first_order:.2f} | {r.median_ratio_ig:.2f} | {r.median_ratio_first:.2f} |")
    w()
    w("## Does alignment with g explain success beyond ‖δ‖? (α = 1, all non-random deltas and pairs pooled)")
    w()
    w("| domain | n | R² success ~ log‖δ‖ | + cos(g,δ) | R² success ~ g·δ | partial Spearman(success, cos ∣ log‖δ‖) | partial Spearman(Δm, cos ∣ log‖δ‖) |")
    w("|---|---|---|---|---|---|---|")
    for _, r in EX.iterrows():
        w(f"| {r.domain} | {r.n} | {r.R2_success_lognorm:.3f} | {r.R2_success_lognorm_plus_cos:.3f} | {r.R2_success_gdotdelta:.3f} | "
          f"{r.partial_spearman_success_cos_given_norm:.2f} | {r.partial_spearman_dm_cos_given_norm:.2f} |")
    w()
    (S11 / "jacobian_summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["10", "11"]:
        {"10": stage10, "11": stage11}[s]()
