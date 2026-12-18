"""Freeze configs/pilot_v3_confirm.json (run once, before any confirmation job; then commit)."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.v3.freeze import content_hash, sha256_file  # noqa: E402

DOMS = ["weekday", "month", "symbol"]
sel = json.loads((ROOT / "results/pilot_v3/stage16/primary_selection.json").read_text())
scal = json.loads((ROOT / "results/pilot_v3/prep/scalars.json").read_text())
cfg2 = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text())
bexp = json.loads((ROOT / "configs/pilot_v3_binding_explore.json").read_text())["binding"]

artifacts = ([f"cache/pilot_v3/prep_{d}.pt" for d in DOMS] + [f"cache/pilot_v3/stage17/specs_{d}.pt" for d in DOMS] +
             [f"cache/stage4/fit_{d}.pt" for d in DOMS] +
             ["cache/pilot_v3/wikitext_stats.pt", "cache/pilot_v3/stage18/binding_fit_region.pt",
              "results/pilot_v3/prep/scalars.json", "results/pilot_v3/stage16/primary_selection.json",
              "configs/pilot_v2_stage8.json"])
code = ["scripts/v3_codebook.py", "scripts/v3_binding.py", "scripts/v3_prep.py", "scripts/v3_stage17_fit.py",
        "src/looplens/v3/controls.py", "src/looplens/v3/binding.py", "src/looplens/v3/stats.py", "src/looplens/v3/freeze.py",
        "src/looplens/v2/core.py", "src/looplens/models/ouro_adapter.py", "src/looplens/models/loop_hooks.py",
        "src/looplens/data/codebook.py"]
t0 = time.time()
cfg = {
    "name": "Pilot v3 confirmation config (frozen)",
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    "base_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
    "rule": "No parameter in this file may be changed after confirmation jobs start; confirmation worlds are never used "
            "to choose scalars, ranks, methods, positions or thresholds. Confirmation jobs verify every hash below.",
    "model": {"id": "ByteDance/Ouro-1.4B", "revision": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1", "dtype": "bfloat16",
              "exit_at_step": 3, "use_cache": False},
    "codebook": {"task": "T2 codebook, c -> succ(c) within world; success = argmax over the world's table codes == target code",
                 "domains": DOMS, "namespace": "confirm3", "worlds": [0, 299], "sites": ["post", "L12"],
                 "seed_root": 20261219, "bootstrap": {"B": 2000, "seed": 3101, "unit": "world, stratified by domain"}},
    "stage14": {"pairs": [[1, 3], [3, 1], [2, 3]],
                "conditions": ["A_target", "B_src_oracle", "C_nm_src_oracle", "D_random_nm(4)", "E_cos_random(8)",
                               "E_cos_random_extra(+24; weekday & month, post, L1->L3)", "F_wrong_class_nm", "F_wrong_class_cm",
                               "G_projection", "H_flip_perp", "I_other_world_nm", "I_other_world_cm", "J_cov_random(8)",
                               "K_subspace_random(8; skipped if PCA k < 4)"],
                "K_subspace": {"energy": 0.9, "kmax": 64, "fit": "uncentred PCA of training deltas of the source loop"},
                "primary": "post, weekday + month, world mean over the 3 pairs, C - E (and C - J, C - K for Case B)"},
    "stage16": {"primary_scalar": sel["primary_unlabeled_scalar"], "selection": sel,
                "primary_pairs": [[1, 3], [1, 2], [2, 3]], "offline_pairs": [[3, 1], [2, 1], [3, 2]],
                "natives": ["N0_native", "N1_native_valscalar", "N2_native_kappa", "N2ls_native_lsslope"],
                "kappa": {d: scal["domains"][d]["kappa"] for d in DOMS},
                "kappa_ls": {d: scal["domains"][d]["kappa_ls"] for d in DOMS},
                "S7_C12p_from": "configs/pilot_v2_stage8.json alpha[d|group|i|j|C12p_scalar_pred]",
                "primary": "N1_native_valscalar - primary scalar, 3 primary pairs x 3 domains x 2 sites (Case D: CI upper <= 3 pp)"},
    "stage17": {"methods": ["M1", "M1full", "M2", "M2full", "M3_LOLO23", "LOLO12", "LOLO13", "M4", "M5", "M6", "M7", "M8",
                            "M9", "M9full", "M10", "X_M1t1", "X_M1t2", "X_M1t3", "AVG_train_loops"],
                "primary": "M2 - M1, loops 1-3 x 3 domains x 2 sites (Case E: CI lower >= -1 pp, params(M2) <= 1/2 params(M1))"},
    "binding": {**{k: v for k, v in bexp.items() if k != "status"}, "namespace": "bconfirm3", "worlds": [0, 299],
                "label": "LEXICAL replication at the attribute token (q_attr). Never used for Case F; the non-lexical "
                         "binding test is INCONCLUSIVE (no non-lexical causal mediator, plan amendment (d)).",
                "conditions": ["N0_native", "C2_direct", "C3_pred_transplant", "C4_src_oracle", "C7_nm_src_oracle",
                               "C5_target_patch", "E_cos_random(8)", "D_random_nm(2)", "F_wrong_attr_nm"]},
    "stage19": {"ouro_2p6b": {"id": "ByteDance/Ouro-2.6B", "revision": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
                              "domains": ["weekday", "month"], "site": "post", "pairs": [[1, 3], [3, 1], [2, 3]],
                              "editors": "ridge-RRR rank N-1 on edtrain 0-191, lambda on 192-239",
                              "test": "o26test 0-149", "conditions": ["C1", "C2", "C3", "C4", "C5", "C7", "E(8)", "S3 (frozen primary scalar)"],
                              "skip_rule": "hook checks fail or remaining budget < 0.6 GPU-h", "status": "exploratory"},
                "qwen": {"reuse": "v2 Stage 12 valid causal sites", "add": "E (8 directions)",
                         "report": "C7 - E with the C5 ceiling; (C7 - E)/C5", "status": "reference only"}},
    "decision_rules": {
        "A": "C - E >= 10 pp and CI lower > 0 (confirm, post, weekday + month, 3 pairs pooled)",
        "B": "A holds and C - J, C - K CI lower > 0",
        "C": "C - E CI inside [-5, +5] pp and Stage 15 isotropic M4 explains C7 within +-5 pp",
        "D": "N1 - S* CI upper <= 3 pp (primary pairs x 3 domains x 2 sites)",
        "E": "M2 - M1 CI lower >= -1 pp and params(M2) <= 1/2 params(M1)",
        "F": "non-lexical binding transfer: not testable (INCONCLUSIVE) - no non-lexical mediator",
        "G": "lexical-only: patterns hold only where the edited position carries the lexical token"},
    "artifacts_sha256": {a: sha256_file(ROOT / a) for a in artifacts},
    "code_sha256": {c: sha256_file(ROOT / c) for c in code},
}
cfg["sha256_of_content"] = content_hash(cfg)
(ROOT / "configs/pilot_v3_confirm.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
print("frozen", cfg["sha256_of_content"], f"{time.time() - t0:.0f}s")
