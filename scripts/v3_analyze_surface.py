"""Pilot v3 Stage 15 analysis (CPU): norm-angle response surfaces, real-operation coordinates, explanatory models.

Surface runs: test worlds 0-31 (post-norm). Real operations: Stage 14/16 exploration runs on test worlds 0-59.
Models (logistic regression on natural-spline features; 8-fold GroupKFold by world):
  M0 alpha | M1 cosine | M2 a_par = alpha*c | M3 alpha + c + alpha:c | M4 a_par + a_perp | M5 M4 + direction-type
  indicators (semantic, covariance) and their interaction with a_par.
Residual gap: M4 fitted on isotropic-random grid points only predicts real operations and matched controls; residual =
actual - predicted success (world bootstrap).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.evaluation.plotting import DIV_CMAP, INK, INK2, SEQ_CMAP, SLOTS, save, setup  # noqa: E402
from looplens.v3.stats import boot_mean  # noqa: E402
from v3_analyze import PAIR_LBL, load  # noqa: E402

RUNS = ROOT / "results/pilot_v3/runs"
OUT = ROOT / "results/pilot_v3/stage15"
FIG = ROOT / "figures/v3"
DOMS = ["weekday", "month", "symbol"]
PAIRS = [(1, 3), (3, 1), (2, 3)]
ALPHA = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
COS = [round(0.1 * k, 1) for k in range(11)]
REAL = {("S16", "N0_native"): "native", ("S16", "C2_direct"): "direct", ("S16", "S0_unit"): "pred. transplant (C3)",
        ("S14", "B_src_oracle"): "source oracle (C4)", ("S14", "C_nm_src_oracle"): "nm source oracle (C7)",
        ("S16", "S7_valscalar"): "val-scaled transplant (C12p)", ("S16", "S3_example_norm"): "S3-scaled transplant"}
CONTROLS = ["E_cos_random", "J_cov_random", "K_subspace_random", "H_flip_perp", "G_projection", "F_wrong_class_cm",
            "I_other_world_cm"]
OPCOL = {"native": SLOTS[0], "direct": SLOTS[1], "pred. transplant (C3)": SLOTS[5], "source oracle (C4)": SLOTS[6],
         "nm source oracle (C7)": SLOTS[2], "val-scaled transplant (C12p)": SLOTS[4], "S3-scaled transplant": SLOTS[7]}


def load_surface():
    out = []
    for d in DOMS:
        r = pd.read_parquet(RUNS / f"surface_test_{d}_runs.parquet")
        b = pd.read_parquet(RUNS / f"surface_test_{d}_blocks.parquet")
        it = pd.read_parquet(RUNS / f"surface_test_{d}_items.parquet")[["item", "world"]]
        r = r.merge(b, on="block").merge(it, on="item")
        r["domain"] = d
        out.append(r)
    return pd.concat(out, ignore_index=True)


def expand_pairs(S):
    """Rows per (pair, vtype): iso and c1 belong to the target loop, copied to each pair with that target."""
    parts = []
    for (i, j) in PAIRS:
        x = S[((S.src == i) & (S.tgt == j)) | ((S.src == 0) & (S.tgt == j))].copy()
        x["pair"] = PAIR_LBL(i, j)
        c1 = x[x.cond == "c1"]
        x = x[x.cond != "c1"]
        for vt in ("iso", "cov", "sem"):
            parts.append(c1.assign(vtype=vt))
        parts.append(x)
    P = pd.concat(parts, ignore_index=True)
    P["a_par"] = P.alpha * P.cgrid
    P["a_perp"] = P.alpha * np.sqrt(np.clip(1 - P.cgrid ** 2, 0, None))
    return P


def grid_table(P):
    it = P.groupby(["domain", "pair", "vtype", "alpha", "cgrid", "world", "item"]).agg(
        success=("success", "mean"), tp=("target_prob_change", "mean"), mc=("margin_change", "mean")).reset_index()
    wd = it.groupby(["domain", "pair", "vtype", "alpha", "cgrid", "world"])[["success", "tp", "mc"]].mean().reset_index()
    T = wd.groupby(["domain", "pair", "vtype", "alpha", "cgrid"]).agg(
        success=("success", "mean"), target_prob_change=("tp", "mean"), margin_change=("mc", "mean"),
        n_worlds=("world", "nunique")).reset_index()
    return T, wd


def features(df, model):
    from sklearn.preprocessing import SplineTransformer
    la = np.log(df.alpha.to_numpy())[:, None]
    c = df.cgrid.to_numpy()[:, None]
    ap, aq = df.a_par.to_numpy()[:, None], df.a_perp.to_numpy()[:, None]
    sem = (df.vtype == "sem").to_numpy(float)[:, None]
    cov = (df.vtype == "cov").to_numpy(float)[:, None]

    def sp(x, lo, hi):
        t = SplineTransformer(n_knots=6, degree=3, extrapolation="linear")
        t.fit(np.linspace(lo, hi, 50)[:, None])
        return t.transform(x)
    Sla, Sc = sp(la, np.log(0.25), np.log(2.0)), sp(c, -0.2, 1.0)
    Sap, Saq = sp(ap, -0.5, 2.0), sp(aq, 0.0, 2.0)
    if model == "M0":
        return Sla
    if model == "M1":
        return Sc
    if model == "M2":
        return Sap
    if model == "M3":
        return np.hstack([Sla, Sc, (Sla[:, :, None] * Sc[:, None, :]).reshape(len(df), -1)])
    if model == "M4":
        return np.hstack([Sap, Saq])
    if model == "M5":
        return np.hstack([Sap, Saq, sem, cov, sem * Sap, cov * Sap])
    raise ValueError(model)


def metrics(y, p):
    from sklearn.metrics import brier_score_loss, roc_auc_score
    p = np.clip(p, 1e-6, 1 - 1e-6)
    nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan
    return {"nll": nll, "brier": brier_score_loss(y, p), "auroc": auc, "ece": ece}


def fit_lr(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=3000).fit(X, y)


def models(P):
    from sklearn.model_selection import GroupKFold
    rows = []
    for (d, pair), x in P.groupby(["domain", "pair"]):
        x = x.reset_index(drop=True)
        y = x.success.to_numpy(float)
        g = x.world.to_numpy()
        for m in ("M0", "M1", "M2", "M3", "M4", "M5"):
            X = features(x, m)
            pred = np.zeros(len(x))
            for tr, te in GroupKFold(8).split(X, y, g):
                pred[te] = fit_lr(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            r = metrics(y, pred)
            sem = (x.vtype == "sem").to_numpy()
            rs = metrics(y[sem], pred[sem])
            rows.append({"domain": d, "pair": pair, "model": m, **r, "n_rows": len(x), "n_worlds": len(set(g)),
                         **{f"{k}_sem_rows": v for k, v in rs.items()},
                         "residual_sem_rows": float(y[sem].mean() - pred[sem].mean()),
                         "residual_random_rows": float(y[~sem].mean() - pred[~sem].mean())})
            print(d, pair, m, {k: round(v, 4) for k, v in r.items()}, flush=True)
    return pd.DataFrame(rows)


def real_ops():
    a = load("explore", 14)
    a = a[a.cond.isin(["B_src_oracle", "C_nm_src_oracle"] + CONTROLS)]
    a["stg"] = "S14"
    b = load("explore", 16)
    b = b[b.cond.isin(["N0_native", "C2_direct", "S0_unit", "S7_valscalar", "S3_example_norm"])]
    b["stg"] = "S16"
    R = pd.concat([a, b], ignore_index=True)
    R = R[R.group == "post"]
    rows = []
    for (i, j) in PAIRS:
        x = R[((R.src == i) & (R.tgt == j)) | ((R.cond == "N0_native") & (R.src == j) & (R.tgt == j))].copy()
        x["pair"] = PAIR_LBL(i, j)
        rows.append(x)
    R = pd.concat(rows, ignore_index=True)
    R["op"] = [REAL.get((s, c), c) for s, c in zip(R.stg, R.cond)]
    R["alpha"] = R.rel_norm.astype(float)
    R["cgrid"] = R.cos_u.astype(float)
    R["a_par"] = R.alpha * R.cgrid
    R["a_perp"] = R.alpha * np.sqrt(np.clip(1 - R.cgrid ** 2, 0, None))
    R["vtype"] = "real"
    return R


def residuals(P, R):
    rows = []
    for (d, pair), x in P[P.vtype == "iso"].groupby(["domain", "pair"]):
        mdl = fit_lr(features(x, "M4"), x.success.to_numpy(float))
        rr = R[(R.domain == d) & (R.pair == pair)].copy()
        if rr.empty:
            continue
        rr["p"] = mdl.predict_proba(features(rr, "M4"))[:, 1]
        rr["res"] = rr.success.astype(float) - rr.p
        inside = (rr.alpha.between(0.25, 2.0)) & (rr.cgrid.between(0.0, 1.0))
        for op, z in rr.groupby("op"):
            w = z.groupby(["world", "item"]).res.mean().groupby("world").mean().reset_index().assign(domain=d)
            est, lo, hi, n = boot_mean(w, "res")
            rows.append({"domain": d, "pair": pair, "op": op, "actual": z.success.mean(), "predicted_M4_iso": z.p.mean(),
                         "residual": est, "lo": lo, "hi": hi, "n_worlds": n, "frac_inside_grid": inside[z.index].mean(),
                         "alpha_median": z.alpha.median(), "cos_median": z.cgrid.median()})
    return pd.DataFrame(rows)


def main():
    setup()
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    S = load_surface()
    P = expand_pairs(S)
    T, WD = grid_table(P)
    T.to_csv(OUT / "norm_angle_surface.csv", index=False)
    WD.to_parquet(OUT / "norm_angle_surface_per_world.parquet", compression="zstd")
    # semantic minus isotropic at equal (alpha, c): world-paired bootstrap per cell + pooled over c<1
    diffs = []
    for (d, pair), x in WD.groupby(["domain", "pair"]):
        piv = x.pivot_table(index=["world", "alpha", "cgrid"], columns="vtype", values="success").reset_index()
        for comp in (("sem", "iso"), ("cov", "iso"), ("sem", "cov")):
            z = piv[piv.cgrid < 1].assign(diff=lambda q: q[comp[0]] - q[comp[1]], domain=d)
            w = z.groupby(["domain", "world"])["diff"].mean().reset_index()
            est, lo, hi, n = boot_mean(w, "diff")
            diffs.append({"domain": d, "pair": pair, "a": comp[0], "b": comp[1], "scope": "all alpha, c<1",
                          "diff": est, "lo": lo, "hi": hi, "n_worlds": n})
            for a in ALPHA:
                w = z[z.alpha == a].groupby(["domain", "world"])["diff"].mean().reset_index()
                est, lo, hi, n = boot_mean(w, "diff")
                diffs.append({"domain": d, "pair": pair, "a": comp[0], "b": comp[1], "scope": f"alpha={a}, c<1",
                              "diff": est, "lo": lo, "hi": hi, "n_worlds": n})
    pd.DataFrame(diffs).to_csv(OUT / "semantic_vs_random_ci.csv", index=False)
    # real operations: coordinates and quantiles
    R = real_ops()
    q = R.groupby(["domain", "pair", "op"]).agg(
        success=("success", "mean"), n_runs=("success", "size"),
        alpha_q10=("alpha", lambda v: v.quantile(.1)), alpha_q25=("alpha", lambda v: v.quantile(.25)),
        alpha_med=("alpha", "median"), alpha_q75=("alpha", lambda v: v.quantile(.75)),
        alpha_q90=("alpha", lambda v: v.quantile(.9)), cos_q10=("cgrid", lambda v: v.quantile(.1)),
        cos_q25=("cgrid", lambda v: v.quantile(.25)), cos_med=("cgrid", "median"),
        cos_q75=("cgrid", lambda v: v.quantile(.75)), cos_q90=("cgrid", lambda v: v.quantile(.9))).reset_index()
    q.to_csv(OUT / "real_operation_coordinates.csv", index=False)
    R[["domain", "pair", "op", "world", "item", "alpha", "cgrid", "success"]].to_parquet(
        OUT / "real_operation_points.parquet", compression="zstd")
    M = models(P)
    M.to_csv(OUT / "norm_angle_projection_models.csv", index=False)
    RES = residuals(P, R)
    RES.to_csv(OUT / "projection_residual_gap.csv", index=False)
    print(RES.round(3).to_string())
    # ---------------- figure 1: isotropic surface + real ops
    real_ops_main = ["native", "direct", "pred. transplant (C3)", "source oracle (C4)", "nm source oracle (C7)",
                     "val-scaled transplant (C12p)"]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.6))
    for r_, d in enumerate(DOMS):
        for c_, (i, j) in enumerate(PAIRS):
            ax = axes[r_, c_]
            pair = PAIR_LBL(i, j)
            g = T[(T.domain == d) & (T.pair == pair) & (T.vtype == "iso")].pivot(index="alpha", columns="cgrid", values="success")
            ax.imshow(100 * g.to_numpy(), origin="lower", aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=100,
                      extent=(-0.05, 1.05, -0.5, len(ALPHA) - 0.5))
            yy = np.arange(len(ALPHA))
            cs = ax.contour(np.array(COS), yy, 100 * g.to_numpy(), levels=[50, 90], colors=[INK2, INK], linewidths=[0.8, 1.1])
            ax.clabel(cs, fmt="%d%%", fontsize=6)
            for op in real_ops_main:
                z = q[(q.domain == d) & (q.pair == pair) & (q.op == op)]
                if z.empty:
                    continue
                z = z.iloc[0]
                yi = lambda a: np.interp(np.log(a), np.log(ALPHA), yy)  # noqa: E731
                pts = R[(R.domain == d) & (R.pair == pair) & (R.op == op)].sample(min(150, (R.op == op).sum()), random_state=0) \
                    if ((R.domain == d) & (R.pair == pair) & (R.op == op)).sum() else None
                if pts is not None and len(pts):
                    ax.scatter(pts.cgrid.clip(-0.05, 1.05), yi(pts.alpha.clip(0.2, 2.4)), s=2, color=OPCOL[op], alpha=0.25, lw=0)
                ax.plot([z.cos_q25, z.cos_q75], [yi(z.alpha_med)] * 2, color=OPCOL[op], lw=1.4)
                ax.plot([z.cos_med] * 2, [yi(max(z.alpha_q25, 0.2)), yi(min(z.alpha_q75, 2.4))], color=OPCOL[op], lw=1.4)
                ax.plot(z.cos_med, yi(z.alpha_med), "o", ms=4.5, color=OPCOL[op], mec="white", mew=0.7,
                        label=f"{op}" if (r_, c_) == (0, 0) else None)
            ax.set_yticks(yy, [str(a) for a in ALPHA])
            ax.set_xlim(-0.05, 1.05)
            ax.set_title(f"{d} · {pair}", loc="left")
            if c_ == 0:
                ax.set_ylabel("magnitude α = ‖δ‖/‖d_j‖")
            if r_ == 2:
                ax.set_xlabel("cosine to the target delta")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, loc="lower center", ncol=6, fontsize=6.5)
    fig.suptitle("Stage 15 isotropic-random response surface (success, white→blue = 0→100%; contours 50/90%), with real "
                 "operations (median, IQR cross, sampled points)", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, FIG / "norm_angle_surface")
    # ---------------- figure 2: semantic vs random
    for (i, j) in PAIRS:
        pair = PAIR_LBL(i, j)
        fig, axes = plt.subplots(3, 4, figsize=(11, 7.4))
        for r_, d in enumerate(DOMS):
            gs = {vt: T[(T.domain == d) & (T.pair == pair) & (T.vtype == vt)].pivot(index="alpha", columns="cgrid",
                                                                                    values="success").to_numpy()
                  for vt in ("iso", "cov", "sem")}
            for c_, (lab, M_, cmap, lim) in enumerate([("isotropic ⊥", gs["iso"], SEQ_CMAP, (0, 100)),
                                                        ("covariance-matched ⊥", gs["cov"], SEQ_CMAP, (0, 100)),
                                                        ("semantic ⊥ (real δ_i)", gs["sem"], SEQ_CMAP, (0, 100)),
                                                        ("semantic − isotropic (pp)", gs["sem"] - gs["iso"], DIV_CMAP, (-60, 60))]):
                ax = axes[r_, c_]
                ax.imshow(100 * M_, origin="lower", aspect="auto", cmap=cmap, vmin=lim[0], vmax=lim[1],
                          extent=(-0.05, 1.05, -0.5, len(ALPHA) - 0.5))
                if c_ < 3:
                    cs = ax.contour(np.array(COS), np.arange(len(ALPHA)), 100 * M_, levels=[50, 90], colors=[INK2, INK],
                                    linewidths=[0.8, 1.1])
                    ax.clabel(cs, fmt="%d%%", fontsize=6)
                else:
                    for (a_, c__), v in np.ndenumerate(100 * M_):
                        if abs(v) >= 10:
                            ax.text(COS[c__], a_, f"{v:.0f}", ha="center", va="center", fontsize=5,
                                    color="white" if abs(v) > 35 else INK)
                ax.set_yticks(range(len(ALPHA)), [str(a) for a in ALPHA] if c_ == 0 else [])
                ax.set_title(f"{d} · {lab}", loc="left", fontsize=7.5)
                if r_ == 2:
                    ax.set_xlabel("cosine c")
            axes[r_, 0].set_ylabel("α")
        fig.suptitle(f"Stage 15 {pair}: success at equal (α, c) by orthogonal-component type (32 worlds/domain, post-norm)",
                     x=0.01, ha="left", fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save(fig, FIG / f"semantic_vs_random_surface_{pair.replace('→', 'to')}")
    import shutil
    for ext in (".pdf", ".png"):
        shutil.copy((FIG / "semantic_vs_random_surface_L1toL3").with_suffix(ext), (FIG / "semantic_vs_random_surface").with_suffix(ext))
        for f in ("norm_angle_surface", "semantic_vs_random_surface"):
            shutil.copy((FIG / f).with_suffix(ext), (OUT / f).with_suffix(ext))
    print(M.pivot_table(index=["domain", "pair"], columns="model", values="nll").round(4).to_string())
    print(M.pivot_table(index=["domain", "pair"], columns="model", values="auroc").round(4).to_string())


if __name__ == "__main__":
    main()
