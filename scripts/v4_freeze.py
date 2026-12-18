"""Pilot v4: freeze the confirmation configuration (configs/pilot_v4_confirm.json) BEFORE any confirmation-world
intervention run. Records hypotheses / primary contrasts / decision rules (as in PILOT_V4_PLAN.md), data, sites, sample
sizes, seeds, statistics, budget, and sha256 of every artifact and code file the confirmation jobs read.
Confirmation jobs call looplens.v3.freeze.verify(cfg) at start and refuse to run on any mismatch.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.v3.freeze import content_hash, sha256_file  # noqa: E402

S23_PAIRS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [[1, 3], [3, 1], [2, 3]]
S23_WORLDS = int(sys.argv[2]) if len(sys.argv) > 2 else 300

ARTIFACTS = (["PILOT_V4_PLAN.md", "manifests/pilot_v4_confirm_manifest.json", "cache/pilot_v4/o26/o26_prep_info.json"]
             + [f"cache/pilot_v4/clean_confirm4_{d}.npz" for d in ("weekday", "month", "symbol")]
             + [f"cache/pilot_v4/o26/o26_confirm4_{d}.npz" for d in ("weekday", "month")]
             + [f"cache/pilot_v3/prep_{d}.pt" for d in ("weekday", "month", "symbol")]
             + [f"cache/stage4/edtrain_{d}_{x}" for d in ("weekday", "month") for x in ("states.npy", "items.json", "states.done.json")]
             + [f"cache/pilot_v3/stage19/o26_fit_{d}.pt" for d in ("weekday", "month")]
             + [f"cache/pilot_v3/stage19/o26_edtrain_{d}.npz" for d in ("weekday", "month")])
CODE = ["scripts/v4_codebook.py", "scripts/v4_jacobian.py", "scripts/v4_o26.py", "scripts/v4_freeze.py",
        "scripts/v3_codebook.py", "scripts/v3_stage19.py",
        "src/looplens/v4/__init__.py", "src/looplens/v4/design.py", "src/looplens/v4/radial.py", "src/looplens/v4/runner.py",
        "src/looplens/v3/controls.py", "src/looplens/v3/freeze.py", "src/looplens/v3/stats.py", "src/looplens/v2/core.py",
        "src/looplens/models/ouro_adapter.py", "src/looplens/models/loop_hooks.py", "src/looplens/data/codebook.py",
        "src/looplens/data/templates.py"]


def main():
    o26 = json.loads((ROOT / "cache/pilot_v4/o26/o26_prep_info.json").read_text())
    cfg = {
        "pilot": "v4", "plan": "PILOT_V4_PLAN.md", "branch": "cc/pilot-v4",
        "models": {"main": {"id": "ByteDance/Ouro-1.4B", "revision": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"},
                   "stage24": {"id": "ByteDance/Ouro-2.6B", "revision": "1ed04250da1a9936042725d302e81c8fa2ab5abd"},
                   "dtype": "bfloat16", "loops": 4, "exit_at_step": 3},
        "confirmation_set": {"namespace": "confirm4", "worlds": [0, 299], "template": "T2", "position": "query token",
                             "manifest": "manifests/pilot_v4_confirm_manifest.json"},
        "donor_pool": {"namespace": "edtrain", "worlds": [0, 191]}, "validation": {"namespace": "edtrain", "worlds": [192, 239]},
        "exploration": {"1.4B": "confirm3 0-63 (Stages 20-22), 0-31 (Stage 23)", "2.6B": "o26test 0-63"},
        "stage20": {"domains": ["weekday", "month", "symbol"], "site_groups": {"weekday": ["post", "L12"], "month": ["post", "L12"], "symbol": ["post"]},
                    "pairs": [[1, 3], [3, 1], [2, 3]],
                    "conditions": {"weekday|month": ["A", "C", "E", "H", "J", "K", "R1", "R2", "R3", "R4", "R5", "R6"],
                                   "symbol": ["A", "C", "E", "H", "R1", "R4", "R5"]},
                    "n_random_directions": 8, "r3_min_intersection_dim": 4, "degenerate_eps": 1e-6, "min_sin_h_t": 1e-6,
                    "seed": "seed_for(namespace, domain, group, i, j, letter) [v3 scheme], direction index k",
                    "primary": "C - R1, post, weekday+month pooled (domain-stratified), pairs averaged within world",
                    "contrasts": ["C-R1", "C-R2", "C-R3", "C-R4", "R1-E", "C-E", "C-R5", "C-R6", "C-H", "C-J", "C-K"]},
        "stage21": {"domains": ["weekday", "month"], "site": "post", "pairs": [[1, 3], [3, 1], [2, 3]],
                    "donors": {"D1": "A->B", "D2": "A->C", "D3": "C->B", "D4": "C->D", "D5": "B->A", "D6": "random",
                               "D7": "A->B recipient world (= C)"},
                    "groups": {"G1": "norm only", "G2": "v3 C projection on t + donor orthogonal direction",
                               "G3": "span(h,t) double matching + donor residual direction"},
                    "n_D6_directions": {"G1": 2, "G2": 4, "G3": 4}, "schedule": "looplens.v4.design.s21_schedule",
                    "factorial": "per world: same_source = D2-D4, same_target = D3-D4, interaction = D1-D2-D3+D4; primary group G3",
                    "metrics": ["success", "retention", "donor-target hit", "unrelated", "dlogit_B", "dlogit_A", "dlogit_donor_target",
                                "d(logit_B - logit_A)"]},
        "stage22": {"domains": ["weekday", "month"], "site": "post", "within_loops": [3, 1], "cross_pairs": [[1, 3], [3, 1], [2, 3]],
                    "split": "looplens.v4.design.graph_split (seed v4-graph-<domain>, 1/3 of unordered pairs held out, both directions)",
                    "conditions": ["T1", "T2 (oracle ref)", "T3", "T4", "T5", "T6 x2", "T7", "T8"], "variants": ["raw", "nm"],
                    "cross_variants": ["raw", "train_scale", "s3_scale", "oracle_nm"]},
        "stage23": {"domains": ["weekday", "month"], "site": "post", "pairs": S23_PAIRS, "worlds": [0, S23_WORLDS - 1],
                    "taus": [0, 0.25, 0.5, 0.75, 1.0], "R_path_energy": 0.99, "R_emp": "uncentred PCA of all ordered class-pair deltas at the target loop, edtrain 0-191, 90%, <= 64",
                    "R_shared": "pooled unit R_path rows on edtrain 0-31, 90%, <= 64", "n_dirs": {"F1": 2, "F2": 2, "F5": 2, "F1x": 4, "F2x": 4, "R1": 4},
                    "gradient": "reverse mode, one backward per margin index (retain_graph), BF16 model; FP32/FD checked in smoke"},
        "stage24": {"domains": ["weekday", "month"], "site": "post", "pairs": [[1, 3], [3, 1], [2, 3]],
                    "conditions": ["A", "C", "C4", "E", "H", "F_cm", "I_cm", "R1", "R4", "N0", "N1", "C3", "S3"], "n_random_directions": 8,
                    "n1_alpha": {k: v["alpha"] for k, v in o26["alpha"].items()}, "n1_rule": "v2 rule on edtrain 192-239"},
        "statistics": {"unit": "world", "aggregation": "runs -> item (mean over directions) -> world (mean over items, pairs)",
                       "bootstrap": {"B": 2000, "seed": 3101, "pooled_domains": "stratified by domain"},
                       "primary_success": "unconditional; eligible-only reported"},
        "decision_rules": {
            "A": "C-R1 >= 10 pp, CI lower > 0, and C-R1 CI lower > 0 in weekday and in month separately",
            "B": "C-R1 <= 3 pp (point) and R1-E >= 10 pp with CI lower > 0",
            "C": "S21 G3: beta_s on dlogit_A CI<0 and |beta_s(dl_A)| >= 2|beta_s(dl_B)|; beta_t on dlogit_B CI>0 and |beta_t(dl_B)| >= 2|beta_t(dl_A)|",
            "D": "S21 G3: beta_st on d(logit_B - logit_A) CI lower > 0 and beta_st on success >= 5 pp with CI lower > 0",
            "E": "S22 within-loop raw, loops 3+1 pooled: T3-T6 >= 10 pp and T3-T7 >= 10 pp (CI lower > 0) and T2-T3 CI upper <= 5 pp",
            "F": "S23: some R (dim <= 64): F1x-R1 >= (C-R1)/2 with CI lower > 0 and C-F2x >= 10 pp with CI lower > 0 (n/a if C-R1 < 5 pp)",
            "G": "S24: 1.4B Stage 20 outcome class reproduces on 2.6B and C-E CI lower > 0",
            "note": "none of these establishes a causal role of weight sharing"},
        "budget": {"cap_gpu_h": 4.0, "stop_rule": "no job submitted whose estimate would exceed the cap; cuts in PLAN order"},
    }
    cfg["artifacts_sha256"] = {a: sha256_file(ROOT / a) for a in ARTIFACTS}
    cfg["code_sha256"] = {c: sha256_file(ROOT / c) for c in CODE}
    cfg["sha256_of_content"] = content_hash(cfg)
    (ROOT / "configs/pilot_v4_confirm.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print("frozen", cfg["sha256_of_content"])


if __name__ == "__main__":
    main()
