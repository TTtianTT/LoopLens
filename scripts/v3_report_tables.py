"""Render the confirmation-set markdown tables used in PILOT_V3_REPORT.md (results/pilot_v3/report_tables.md)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.v3.stats import boot_mean, paired  # noqa: E402

RES = ROOT / "results/pilot_v3"
DOMS = ["weekday", "month", "symbol"]
pct = lambda x: f"{100 * x:.1f}"  # noqa: E731


def ci(r, signed=True):
    f = "{:+.1f}" if signed else "{:.1f}"
    return f"{f.format(100 * r['diff'])} [{f.format(100 * r['lo'])}, {f.format(100 * r['hi'])}]"


def s14(out):
    d = RES / "stage14/confirm"
    T = pd.read_csv(d / "cosine_matched_controls.csv")
    CI = pd.read_csv(d / "cosine_matched_paired_ci.csv")
    PW = pd.read_parquet(d / "cosine_matched_per_world.parquet")
    lbl = {"E_cos_random": "E 各向同性⊥", "J_cov_random": "J 协方差⊥", "K_subspace_random": "K 语义子空间⊥",
           "G_projection": "G 仅投影", "H_flip_perp": "H ⊥取反", "F_wrong_class_cm": "F_cm 错类⊥",
           "I_other_world_cm": "I_cm 他 world 同类⊥", "C_nm_src_oracle": "C", "A_target": "A 目标 oracle",
           "D_random_nm": "D 仅范数匹配随机"}
    out.append("### S14PRIMARY\n")
    out.append("| 比较（post，weekday + month，3 pair 合并） | 差 pp [95% CI] | a | b | 相对 | world 数 |\n|---|---|---|---|---|---|")
    p = CI[(CI.group == "post") & CI.scope.str.contains("PRIMARY")]
    for r in p.itertuples():
        out.append(f"| {lbl.get(r.a, r.a)} − {lbl.get(r.b, r.b)} | {ci(r._asdict())} | {pct(r.mean_a)} | {pct(r.mean_b)} | "
                   f"{100 * r.rel:+.0f}% | {r.n_worlds} |")
    out.append("\n逐域（post，3 pair 合并）C − E / C − J / C − K：\n")
    out.append("| 域 | C − E | C − J | C − K | C − G | C − H |\n|---|---|---|---|---|---|")
    for dm in DOMS:
        x = CI[(CI.group == "post") & (CI.scope == f"{dm}|pooled pairs")].set_index("b")
        x = x[x.a == "C_nm_src_oracle"]
        if x.empty:
            continue
        out.append(f"| {dm} | " + " | ".join(ci(x.loc[b]) for b in ("E_cos_random", "J_cov_random", "K_subspace_random",
                                                                      "G_projection", "H_flip_perp")) + " |")
    x = CI[(CI.group == "L12") & CI.scope.str.startswith("weekday+month")].set_index("b")
    x = x[x.a == "C_nm_src_oracle"]
    out.append(f"| L12（weekday + month） | " + " | ".join(ci(x.loc[b]) for b in ("E_cos_random", "J_cov_random",
                                                                                "K_subspace_random", "G_projection",
                                                                                "H_flip_perp")) + " |")
    out.append("\n### S14TABLE\n")
    conds = ["A_target", "C_nm_src_oracle", "B_src_oracle", "I_other_world_cm", "E_cos_random", "J_cov_random",
             "K_subspace_random", "G_projection", "H_flip_perp", "F_wrong_class_cm", "D_random_nm"]
    cols = [(dm, p) for dm in DOMS for p in ("L1→L3", "L3→L1", "L2→L3")]
    out.append("| 条件 | " + " | ".join(f"{dm[:3]} {p}" for dm, p in cols) + " |\n|---|" + "---|" * len(cols))
    t = T[T.group == "post"].set_index(["cond", "domain", "pair"])
    for c in conds:
        out.append(f"| {lbl.get(c, c.replace('_', ' '))} | " + " | ".join(pct(t.loc[(c, dm, p)].success) for dm, p in cols) + " |")
    nw = T[T.group == "post"].groupby("domain").n_worlds.max().to_dict()
    cov = T[T.group == "post"].groupby("domain").eligible_coverage.mean().round(3).to_dict()
    out.append(f"\nworld 数：{nw}；eligible coverage：{cov}。cos(d_i, d_j) 中位数与范数比见 `success_by_cos_and_norm_ratio.csv`。")
    # orthogonal-component sources pooled over 3 domains x 3 pairs
    out.append("\n### S14ORTH\n")
    w = PW[PW.group == "post"].groupby(["cond", "domain", "world"]).success.mean().reset_index()
    out.append("| 正交分量来源（投影与范数都相同） | 成功率 [95% CI] | C − 该条件 |\n|---|---|---|")
    wc = w[w.cond == "C_nm_src_oracle"]
    for c in ["C_nm_src_oracle", "I_other_world_cm", "E_cos_random", "K_subspace_random", "J_cov_random",
              "F_wrong_class_cm", "H_flip_perp", "G_projection"]:
        x = w[w.cond == c]
        est, lo, hi, n = boot_mean(x)
        r = paired(wc, x) if c != "C_nm_src_oracle" else None
        out.append(f"| {lbl[c]}{'（真实 d_i 的 ⊥）' if c == 'C_nm_src_oracle' else ''} | {pct(est)} [{pct(lo)}, {pct(hi)}] | "
                   f"{ci(r) if r else '—'} |")
    out.append(f"\n（3 域 × 3 pair，world 先在 pair 间平均；n = {n} 个 world。）")
    mc = pd.read_csv(d / "monte_carlo_stability.csv")
    out.append("\n### MC\n")
    out.append("; ".join(f"{r.domain}: E8 {pct(r.E_8dirs)}% vs E32 {pct(r.E_32dirs)}%，差 {100 * r.diff_32_minus_8:+.2f} pp "
                         f"[{100 * r.lo:+.2f}, {100 * r.hi:+.2f}]，方向间 SD {r.mean_within_item_sd:.2f}" for r in mc.itertuples()))
    nc = pd.read_csv(d / "numerical_checks.csv")
    out.append("\n### BF16\n")
    out.append(f"norm ratio {nc['bf16_norm_ratio_min'].min():.4f}–{nc['bf16_norm_ratio_max'].max():.4f}, "
               f"cos ≥ {nc['bf16_cos_min'].min():.5f}; FP64 max norm_err {nc['norm_err|max'].max():.1e}, "
               f"cos_err {nc['cos_err|max'].max():.1e}, orth_err {nc['orth_err|max'].max():.1e}")
    out.append("\n### cases14\n" + (d / "cases.json").read_text())


def s16(out):
    d = RES / "stage16/confirm"
    T = pd.read_csv(d / "unlabeled_scaling.csv")
    CI = pd.read_csv(d / "unlabeled_scaling_paired_ci.csv")
    p = CI[CI.scope.str.startswith("PRIMARY")]
    out.append("### S16TABLE\n")
    out.append("| 方法 | 信息类别 | 平均成功率（18 单元） | N1 − 该方法 [95% CI] |\n|---|---|---|---|")
    n1 = p[p.a == "N1_native_valscalar"].set_index("b")
    order = ["C2_direct", "S0_unit", "S1_wiki_rms", "S2_wiki_crms", "S3_example_norm", "S4_example_cnorm", "S5_wiki_median",
             "S1k_wiki_rms", "S2k_wiki_crms", "S3k_example_norm", "S4k_example_cnorm", "S5k_wiki_median", "S5t_task_median",
             "S6_editor_ratio", "C6_nm_to_native", "S7_valscalar", "S8_oracle_norm"]
    prim = T[T.primary_pair]
    for c in order:
        x = prim[prim.cond == c]
        r = n1.loc[c] if c in n1.index else None
        out.append(f"| {c}{' ★' if c == 'S3_example_norm' else ''} | {x.category.iloc[0] if len(x) else ''} | "
                   f"{pct(x.success.mean())} | {ci(r) if r is not None else '—'} |")
    nat = T[(T.src == T.tgt)]
    for c in ("N0_native", "N1_native_valscalar", "N2_native_kappa", "N2ls_native_lsslope"):
        x = nat[(nat.cond == c) & nat.tgt.isin([2, 3])]
        out.append(f"| {c}（目标 loop 2、3） | native | {pct(x.success.mean())} | — |")
    out.append("\n主比较（3 主 pair × 3 域 × 2 site，世界先在 6 个单元间平均）：\n")
    out.append("| 比较 | 差 pp [95% CI] | a | b | n |\n|---|---|---|---|---|")
    for r in p.itertuples():
        if r.b == "S3_example_norm" or (r.a, r.b) in (("N1_native_valscalar", "N0_native"), ("N2_native_kappa", "N0_native"),
                                                      ("N1_native_valscalar", "S7_valscalar"), ("N0_native", "S7_valscalar")) \
                or r.a == "S3_example_norm":
            out.append(f"| {r.a} − {r.b} | {ci(r._asdict())} | {pct(r.mean_a)} | {pct(r.mean_b)} | {r.n_worlds} |")
    out.append("\n逐（域 × site × pair）的 N1 − S3（pp）：\n")
    q = CI[(CI.a == "N1_native_valscalar") & (CI.b == "S3_example_norm") & ~CI.scope.str.startswith("PRIMARY")
           & CI.scope.str.contains("→")]
    out.append(f"范围 {100 * q['diff'].min():+.1f} 至 {100 * q['diff'].max():+.1f}；CI 上限最大 {100 * q.hi.max():+.1f}"
               f"（{q.loc[q.hi.idxmax(), 'scope']}）；18 个单元中 CI 上限 ≤ 3 pp 的有 {(q.hi <= 0.03).sum()} 个。")
    off = T[~T.primary_pair & (T.src != T.tgt)]
    out.append("\n离线 pair（i > j，不可部署）平均成功率：" + "，".join(
        f"{c} {pct(off[off.cond == c].success.mean())}" for c in ("C2_direct", "S0_unit", "S1_wiki_rms", "S3_example_norm",
                                                                  "S7_valscalar", "S8_oracle_norm")))
    out.append("\n### S8TABLE\n")
    out.append("| 域 | site | 目标 loop | N0 | N1（验证标量 α） | N2（κ） | N2ls | S3 迁移（L1→j 与 L2→3） |\n|---|---|---|---|---|---|---|---|")
    cfg2 = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text())
    for dm in DOMS:
        for g in ("post", "L12"):
            for j in (2, 3):
                x = T[(T.domain == dm) & (T.group == g) & (T.src == j) & (T.tgt == j)].set_index("cond").success
                s3 = T[(T.domain == dm) & (T.group == g) & (T.tgt == j) & (T.cond == "S3_example_norm") & T.primary_pair]
                a1 = cfg2["alpha"][f"{dm}|{g}|{j}|{j}|C12p_scalar_pred"]
                out.append(f"| {dm} | {g} | {j} | {pct(x['N0_native'])} | {pct(x['N1_native_valscalar'])} ({a1}) | "
                           f"{pct(x['N2_native_kappa'])} | {pct(x['N2ls_native_lsslope'])} | "
                           + " / ".join(f"{r.pair} {pct(r.success)}" for r in s3.itertuples()) + " |")
    out.append("\n### caseD\n" + (d / "case_D.json").read_text())


def s17(out):
    d = RES / "stage17/confirm"
    T = pd.read_csv(d / "shared_editor_confirm.csv")
    CI = pd.read_csv(d / "shared_editor_paired_ci.csv")
    L = pd.read_csv(d / "shared_editor_leave_one_loop_out.csv")
    cap = pd.read_csv(d / "shared_editor_capacity.csv")
    out.append("### S17TABLE\n")
    ms = ["M1", "M1full", "M2", "M2full", "M4", "M5", "M6", "M7", "M8", "M9", "M9full", "M10"]
    out.append("| 方法 | 参数（weekday post） | 平均成功率（loop 1–3 × 3 域 × 2 site） | 最差单元 | post 平均 | L12 平均 |\n|---|---|---|---|---|---|")
    for m in ms:
        x = T[T.method == m]
        pr = cap[(cap.method == m) & (cap.domain == "weekday") & (cap.group == "post")].params
        out.append(f"| {m} | {int(pr.iloc[0]) if len(pr) and pr.notna().all() else ''} | {pct(x.success.mean())} | "
                   f"{pct(x.success.min())} | {pct(x[x.group == 'post'].success.mean())} | {pct(x[x.group == 'L12'].success.mean())} |")
    p = CI[CI.scope.str.startswith("PRIMARY")]
    out.append("\n| 公平比较 | 差 pp [95% CI] | 控制的量 |\n|---|---|---|")
    for r in p.itertuples():
        out.append(f"| {r.a} − {r.b} | {ci(r._asdict())} | {r.fairness} |")
    out.append("\n逐（域 × site）的 M2 − M1：" + "；".join(
        f"{r.scope} {ci(r._asdict())}" for r in CI[(CI.a == "M2") & (CI.b == "M1") & ~CI.scope.str.startswith("PRIMARY")].itertuples()))
    out.append("\n### S17LOLO\n")
    x = L[L.domain == "pooled"]
    out.append("| 留出 loop | 训练 loop | site | 留出 loop 上：LOLO | 同 loop 的 M2（见过） | M1 专用 | 训练 loop 的 M1 直接用 | 两训练 loop 算子平均 | LOLO − M2 [95% CI] |\n|---|---|---|---|---|---|---|---|---|")
    for r in x.sort_values(["held_out_loop", "group"]).itertuples():
        dcols = [c for c in L.columns if c.startswith("direct_M1t")]
        dv = " / ".join(pct(getattr(r, c)) for c in dcols if not np.isnan(getattr(r, c)))
        out.append(f"| {r.held_out_loop} | {r.trained_on} | {r.group} | {pct(r.lolo_on_heldout)} | {pct(r.M2_in_distribution)} | "
                   f"{pct(r.M1_loop_specific)} | {dv} | {pct(r.avg_train_operators)} | "
                   f"{100 * r.lolo_minus_M2:+.1f} [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}] |")
    per = L[L.domain != "pooled"]
    out.append("\n逐域 LOLO（留出 loop 1，post）：" + "，".join(
        f"{r.domain} {pct(r.lolo_on_heldout)}（M2 {pct(r.M2_in_distribution)}）"
        for r in per[(per.held_out_loop == 1) & (per.group == "post")].itertuples()))
    m10 = T[T.method == "M10"]
    out.append(f"\n### M10\nM10 在确认集上 {pct(m10.success.min())}–{pct(m10.success.max())}%（平均 {pct(m10.success.mean())}%）")
    out.append("\n### caseE\n" + (d / "case_E.json").read_text())


def s18(out):
    out.append("### S18TABLE\n")
    T = pd.read_csv(RES / "stage18/binding_task_results.csv")
    CI = pd.read_csv(RES / "stage18/binding_task_paired_ci.csv")
    order = ["C5_target_patch", "N0_native", "C2_direct", "C3_pred_transplant", "C4_src_oracle", "C7_nm_src_oracle",
             "E_cos_random", "D_random_nm", "F_wrong_attr_nm"]
    for ns in ("bconfirm3",):
        g = T[T.ns == ns]
        ps = ["L1→L3", "L3→L1", "L2→L3"]
        out.append(f"确认集 bconfirm3（{int(g.n_worlds.max())} 个 world，eligible {g.eligible_coverage.mean():.3f}）：\n")
        out.append("| 条件 | " + " | ".join(ps) + " |\n|---|---|---|---|")
        for c in order:
            x = g[g.cond == c].set_index("pair")
            out.append(f"| {c} | " + " | ".join(f"{pct(x.loc[p].success)} [{pct(x.loc[p].lo)}, {pct(x.loc[p].hi)}]" for p in ps) + " |")
        c2 = CI[CI.ns == ns]
        out.append("\n| 比较 | 合并 3 pair | L1→L3 | L3→L1 | L2→L3 |\n|---|---|---|---|---|")
        for a, b in (("C7_nm_src_oracle", "E_cos_random"), ("C3_pred_transplant", "N0_native"), ("C2_direct", "N0_native"),
                     ("C5_target_patch", "C7_nm_src_oracle")):
            z = c2[(c2.a == a) & (c2.b == b)].set_index("scope")
            out.append(f"| {a} − {b} | " + " | ".join(ci(z.loc[s]) for s in ("pooled 3 pairs", "L1→L3", "L3→L1", "L2→L3")) + " |")
        e = T[T.ns == "bcalib"]
        out.append(f"\n探索集（bcalib）与确认集逐单元最大差：{100 * (e.set_index(['pair', 'cond']).success - g.set_index(['pair', 'cond']).success).abs().max():.1f} pp。")


def s19(out):
    p = RES / "stage19/cross_model_conditions.csv"
    if not p.exists():
        return
    T = pd.read_csv(p)
    CI = pd.read_csv(RES / "stage19/cross_model_paired_ci.csv")
    out.append("### S19TABLE\n")
    conds = ["C1_native", "C2_direct", "C3_pred_transplant", "S3_example_norm", "C4_src_oracle", "C7_nm_src_oracle",
             "E_cos_random", "C5_target_patch"]
    cols = [(dm, pr) for dm in ("weekday", "month") for pr in ("L1→L3", "L3→L1", "L2→L3")]
    for m in ("Ouro-2.6B (o26test)", "Ouro-1.4B (confirm3)"):
        t = T[T.model == m].set_index(["cond", "domain", "pair"])
        out.append(f"\n{m}（post，成功率 %）：\n")
        out.append("| 条件 | " + " | ".join(f"{dm[:3]} {pr}" for dm, pr in cols) + " |\n|---|" + "---|" * len(cols))
        for c in conds:
            out.append(f"| {c} | " + " | ".join(pct(t.loc[(c, dm, pr)].success) if (c, dm, pr) in t.index else "—"
                                                for dm, pr in cols) + " |")
    out.append("\n| 比较（weekday + month，3 pair 合并） | Ouro-1.4B | Ouro-2.6B |\n|---|---|---|")
    for a, b in (("C7_nm_src_oracle", "E_cos_random"), ("C3_pred_transplant", "C1_native"), ("S3_example_norm", "C1_native"),
                 ("C2_direct", "C1_native"), ("C7_nm_src_oracle", "C4_src_oracle"), ("S3_example_norm", "C3_pred_transplant")):
        z = CI[(CI.scope == "weekday+month, pooled pairs") & (CI.a == a) & (CI.b == b)].set_index("model")
        out.append(f"| {a} − {b} | {ci(z.loc['Ouro-1.4B (confirm3)'])} | {ci(z.loc['Ouro-2.6B (o26test)'])} |")
    out.append("\n### S19QWEN\n")
    q = T[T.model.str.startswith("Qwen")]
    out.append("| pair | C1 native | C4 | C7 | E | C5 | C7 − E |\n|---|---|---|---|---|---|---|")
    for pr, x in q.groupby("pair"):
        x = x.set_index("cond").success
        out.append(f"| {pr} | {pct(x['C1_native'])} | {pct(x['C4_src_oracle'])} | {pct(x['C7_nm_src_oracle'])} | "
                   f"{pct(x['E_cos_random'])} | {pct(x['C5_target_patch'])} | {100 * (x['C7_nm_src_oracle'] - x['E_cos_random']):+.1f} |")
    z = CI[CI.model.str.startswith("Qwen")]
    out.append("\n" + "；".join(f"{r.scope}: {r.a} − {r.b} = {ci(r._asdict())}（/C5 = {100 * r.diff_over_C5:+.1f}%）"
                               for r in z.itertuples()))
    o = CI[(CI.a == "C7_nm_src_oracle") & (CI.b == "E_cos_random") & CI.scope.str.startswith("weekday+month")]
    out.append("\nC7 − E 占 C5 的比例：" + "；".join(f"{r.model} {100 * r.diff_over_C5:+.1f}%" for r in o.itertuples()))


def main():
    out = []
    for f in (s14, s16, s17, s18, s19):
        try:
            f(out)
        except (FileNotFoundError, KeyError) as e:
            out.append(f"\n(missing in {f.__name__}: {e!r})")
        out.append("")
    (RES / "report_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
