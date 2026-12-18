"""Pilot v5: freeze the confirmation configuration (configs/pilot_v5_confirm.json) BEFORE any confirmation-world run.
Records hypotheses / primary contrasts / decision rules (as in PILOT_V5_PLAN.md), sets, domains, pairs, sites, bases, rank
grid, gradient budgets, statistics, seeds, budget, and the sha256 of every artifact and code file the confirmation jobs
read. Confirmation jobs call looplens.v3.freeze.verify(cfg) at start and refuse to run on any mismatch.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.v3.freeze import content_hash, sha256_file  # noqa: E402

ARTIFACTS = (["PILOT_V5_PLAN.md", "manifests/pilot_v5_confirm_manifest.json", "configs/pilot_v2_stage8.json"]
             + [f"cache/stage4/fit_{d}.pt" for d in ("weekday", "month", "symbol")]
             + [f"cache/pilot_v3/stage17/specs_{d}.pt" for d in ("weekday", "month")])
CODE = ["scripts/v5_common.py", "scripts/v5_s26.py", "scripts/v5_s27.py", "scripts/v5_s28.py", "scripts/v5_s29.py",
        "scripts/v5_s30.py", "scripts/v5_s31.py", "scripts/v5_s32.py", "scripts/v5_freeze.py", "scripts/v5_confirm_manifest.py",
        "src/looplens/v5/__init__.py", "src/looplens/v5/replay.py", "src/looplens/v5/data.py", "src/looplens/v5/runner.py",
        "src/looplens/v5/bases.py",
        "src/looplens/v4/radial.py", "src/looplens/v3/controls.py", "src/looplens/v3/freeze.py", "src/looplens/v3/stats.py",
        "src/looplens/v2/core.py", "src/looplens/v2/dense.py", "src/looplens/editors/rrr.py",
        "src/looplens/models/ouro_adapter.py", "src/looplens/models/loop_hooks.py", "src/looplens/data/codebook.py",
        "src/looplens/data/templates.py"]
RANKS = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]


def main():
    cfg = {
        "pilot": "v5", "plan": "PILOT_V5_PLAN.md", "branch": "cc/pilot-v5",
        "namespace": "confirm5", "n_worlds": 300,
        "models": {"main": {"id": "ByteDance/Ouro-1.4B", "revision": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1", "dtype": "bfloat16"},
                   "stage32": {"id": "ByteDance/Ouro-2.6B", "revision": "1ed04250da1a9936042725d302e81c8fa2ab5abd", "dtype": "bfloat16"},
                   "stage29": {"id": "Qwen/Qwen2.5-1.5B", "revision": "8faed761d45a263340a0528343f099c05c9a4323", "dtype": "float32"},
                   "loops": 4, "exit_at_step": 3, "engine": "looplens.v5.replay.SuffixEngine (verified vs full forward, results/pilot_v5/smoke)"},
        "sets": {"confirmation": "confirm5 0-299 per domain (letters, T2) + T1/T3 renderings + words worlds; confirm5dim (manifest dim_ks.test)",
                 "manifest": "manifests/pilot_v5_confirm_manifest.json",
                 "basis_training": "edtrain 0-149 (letters, T2)", "editor_training": "edtrain 0-191 (v1 artifacts), Stage 30 G: 0-95 / 96-191",
                 "validation": "edtrain 192-239", "qwen_calibration": "calib 0-99",
                 "exploration": "confirm4 0-47 (S26-S30), 0-31 (S31, S32) - not confirmatory"},
        "site": "it{t}_post (core.norm output of loop t), query token, T2 codebook template",
        "domain_validity_rule": "eligible >= 0.90 and oracle A >= 0.95 on eligible items for both pairs (exploration); integer excluded (eligible 0.834, A(L3) 0.914)",
        "stage26": {"domains": ["weekday", "month"], "pairs": [[1, 3], [3, 1]], "train_worlds": [0, 149],
                    "bases": ["B0_local", "B1_clean", "B2_end", "B3_mid", "B4_startend", "B5_interior", "B6_path", "B7_randpath",
                              "B7c_covpath", "B8_wrongpath", "B9_otherworld", "B10_deltapca", "B11_random", "B12_actpca", "B13_editorout"],
                    "configs": {"W": "30 training worlds for every family", "G": "150 path points per item set (B1 150 worlds x 1 point ... B6 30 x 5); 5-point families G == W"},
                    "taus": [0, 0.25, 0.5, 0.75, 1.0], "ranks": RANKS, "free_rank": "min(64, k_e90)", "primary_rank": 48,
                    "pooled_basis": "SVD of pooled unit-normalised raw gradient rows (v4 shared_basis construction)",
                    "interventions": {"full (48, free)": "s: F1 F2 F3 F4 F6 F1x F2x; t: F3 F4 F6", "core (16 32 64)": "s: F3 F4 F6; t: F3",
                                      "sweep (4 8 12 24 96 128)": "s: F3 F4; t: F3"},
                    "primary": "Exp D: F3(s), rank 48, B6|G - B1|G, weekday+month pooled (stratified), pairs averaged within world; and per domain",
                    "key_secondary": ["B6-B3 (equivalence +-3pp)", "B6-B5 (equivalence)", "B6|W-B7c|W (equivalence)", "B6|W-B8|W (equivalence)",
                                      "B6|W-B7|W", "B6|W-B9|W", "B6|G-B2|G", "B6|G-B4|G", "B6-B10/B12/B13", "B6-B11", "B6(r48)-B0 local"]},
        "stage27": {"domains": ["weekday", "month", "symbol"], "pairs": [[1, 3], [3, 1]], "rank": 48, "extra_ranks": ["free", 16, 96],
                    "bases": {"B6nat": "edtrain 0-29, all items, 5 path points", "B6rows": "6300 rows", "B6states": "1050 path states",
                              "B1nat": "150 worlds", "B10": "150 worlds", "B11": "random", "mixed": "equal rows from all included domains (6300)",
                              "lodo": "equal-row mixture of the other domains", "T1/T3/words": "B6nat on edtrain 0-29 rendered with T1 / T3 / words codes",
                              "loco": "B6nat without class c (weak class holdout)"},
                    "tests": {"dom": "confirm5 weekday/month/symbol T2 letters", "tpl": "weekday/month T1, T3", "code": "weekday/month T2 words"},
                    "primary": "macro cross-domain loss (native - transferred B6nat), F3(s), rank 48, 6 ordered train!=test pairs",
                    "C_rule": "macro loss CI upper <= 5pp AND template (T1, T3) and code (words) losses CI upper <= 5pp"},
        "stage28": {"domains": ["weekday", "month"], "train": "edtrain 0-239 contexts; bases edtrain 0-149 loops 1-3", "rank": 48,
                    "deploy_pairs": [[1, 2], [1, 3], [2, 3]], "offline_pairs": [[3, 1], [2, 1], [3, 2]],
                    "conditions": ["N0", "N1", "N2", "N3", "N4", "N5", "N5n", "N4s", "N6", "N6m", "N7", "N7m", "N8", "N8m", "N9", "N9n",
                                   "N10", "N11", "L48", "RRR48", "O1", "O2", "O3"],
                    "rank_sweep": ["N5", "N6", "N7", "N8", "O2"],
                    "D_rule": "deploy pairs pooled, weekday+month: N4 - N5 CI upper <= 3pp AND mean frac_R_r48 of N4 <= 10%",
                    "supervision": "basis trained with semantic counterfactual supervision; label-free at test time; NOT unsupervised"},
        "stage29": {"domains": ["weekday", "month"], "cand_layers": [2, 4, 7, 9, 11, 14, 16, 18, 21],
                    "pairs_primary": [[7, 14], [14, 7]], "pairs_secondary": [[4, 11], [11, 4]],
                    "layer_rule": "calib 0-99: A >= 0.8 and eligible >= 0.7 at the target layer",
                    "alphas": [0.25, 0.5, 0.75, 1.0], "ranks": [48, "free", 16, 96],
                    "E_rule": "both primary pairs, alpha 1, rank 48: E1 F3_B6(s) >= C - 5pp; E2 F4_B6(s) <= 10%; E3 B6-B11 and B6-B1 CI lower > 0; E4 retained energy <= 10%"},
        "stage30": {"domains": ["weekday", "month"], "pair": [1, 3], "basis": "B6|G rank 48 at loop 3", "betas": [0, 0.1, 0.25, 0.5, 1, 2],
                    "types": ["A_iso", "B_cov", "C_inR", "D_outR", "E_wrongcls", "F_wrongdom", "G_editres", "H_lowq"],
                    "realistic": ["E_wrongcls", "F_wrongdom", "G_editres", "H_lowq"],
                    "methods": ["corrupt", "FP", "PCA", "RAND", "SHRINK", "FPn", "PCAm", "RANDm"], "inputs": ["sem", "pred"],
                    "F_rule": "realistic types x beta in {0.5, 1}: FP-corrupt, FP-PCA, FP-SHRINK all CI lower > 0 in >= 5 of 8 cells per input"},
        "stage31": {"domains": {"month": [2, 4, 6, 7, 10, 12], "weekday": [2, 4, 6, 7]}, "class_blocks": "contiguous, offset = world index",
                    "saturation_W_B6": [2, 5, 10, 20, 30, 60], "saturation_W_B1": [5, 10, 20, 30, 60, 150], "candidates_K": [1, 2, 4, 8, 11],
                    "rows_K": 6600, "fix_rows": 750, "thresholds": [0.9, 0.95, 0.99], "descriptive": True},
        "stage32": {"domains": ["weekday", "month"], "n_worlds": 300, "pairs": [[1, 3], [3, 1]], "rank": 48,
                    "G_rule": "pooled: path_item F3(s) >= C - 5pp and F4(s) <= 10%, B6 F3(s) >= C - 5pp and F4 <= 10%; secondary B6|G - B1|G CI lower > 0"},
        "statistics": {"unit": "world", "aggregation": "runs -> item (mean over directions) -> world (mean over items, pairs)",
                       "bootstrap": {"B": 2000, "seed": 3101, "pooled_domains": "stratified by domain"},
                       "primary_success": "unconditional; eligible-only reported", "equivalence_margin_pp": 3,
                       "primary_analyses": ["H26-D", "H27", "H28"], "multiplicity": "none; number of secondary contrasts reported"},
        "seeds": {"directions": "seed_for(namespace, domain, stage, i, j, name, rank) [v3 SeedSequence scheme]",
                  "bases": "fixed 'v5-...' seed strings in the scripts", "worlds": "random.Random('looplens-codebook/confirm5/{domain}/{k}') and v5 codeset/class tags"},
        "decision_rules": {"A": "H26-D CI lower > 0 pooled and in each primary domain",
                           "B": "B6-B3 equivalent -> midpoint suffices; B6-B1 equivalent -> clean suffices; B6-B7c / B6-B8 equivalent -> semantic pairing not needed",
                           "C": "stage27.C_rule", "D": "stage28.D_rule", "E": "stage29.E_rule", "F": "stage30.F_rule", "G": "stage32.G_rule",
                           "note": "none of these establishes a causal role of weight sharing; dense results are references"},
        "budget": {"cap_gpu_h": 6.0, "spent_before_freeze_gpu_h": "see results/pilot_v5/budget.json at freeze",
                   "stop_rule": "no job submitted whose estimate would exceed the cap; cuts in reverse priority (S31 sweeps first)"},
    }
    cfg["artifacts_sha256"] = {a: sha256_file(ROOT / a) for a in ARTIFACTS}
    cfg["code_sha256"] = {c: sha256_file(ROOT / c) for c in CODE}
    cfg["sha256_of_content"] = content_hash(cfg)
    (ROOT / "configs/pilot_v5_confirm.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print("frozen", cfg["sha256_of_content"])


if __name__ == "__main__":
    main()
