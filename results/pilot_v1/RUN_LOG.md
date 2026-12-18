# Pilot v1 run log

GPU budget 16 GPU-h; used **1.69 GPU-h** over 13 Slurm jobs (partition B300q, 1 GPU each; from `sacct`, `scripts/budget.py`).

| job | name | command | state | wall | GPU-h | peak GPU mem (GB) | log |
|---|---|---|---|---|---|---|---|
| 86267 | looplens-fg | foreground srun attempt (hung at task launch, cancelled) | CANCELLED by 2006 | 00:10:07 | 0.169 | not recorded | — |
| 86270 | ll-stage0 | `scripts/stage0_audit.py` | COMPLETED | 00:00:42 | 0.012 | not recorded | logs/slurm-ll-stage0-86270.out |
| 86271 | ll-stage0 | `scripts/stage0_audit.py` | COMPLETED | 00:00:26 | 0.007 | 8.66 | logs/slurm-ll-stage0-86271.out |
| 86279 | ll-extract1 | `scripts/stage1_extract.py` | COMPLETED | 00:00:48 | 0.013 | 3.24 | logs/slurm-ll-extract1-86279.out |
| 86288 | ll-calib4 | `scripts/stage4_calibrate.py` | COMPLETED | 00:01:46 | 0.029 | not recorded | logs/slurm-ll-calib4-86288.out |
| 86289 | ll-ext4 | `scripts/stage4_extract_train.py` | COMPLETED | 00:01:11 | 0.020 | not recorded | logs/slurm-ll-ext4-86289.out |
| 86290 | ll-ext6 | `scripts/stage6_extract.py` | COMPLETED | 00:00:33 | 0.009 | not recorded | logs/slurm-ll-ext6-86290.out |
| 86291 | ll-test4-wd | `scripts/stage4_test.py weekday 300` | COMPLETED | 00:04:12 | 0.070 | 3.74 | logs/slurm-ll-test4-wd-86291.out |
| 86296 | ll-test4-mo | `scripts/stage4_test.py month 300` | COMPLETED | 00:10:24 | 0.173 | 4.18 | logs/slurm-ll-test4-mo-86296.out |
| 86305 | ll-test4-sy | `scripts/stage4_test.py symbol 300` | COMPLETED | 00:11:54 | 0.198 | 4.40 | logs/slurm-ll-test4-sy-86305.out |
| 86317 | ll-test4-in | `scripts/stage4_test.py integer 300` | COMPLETED | 00:24:55 | 0.415 | 5.15 | logs/slurm-ll-test4-in-86317.out |
| 86321 | ll-align6-wd | `scripts/stage6_causal.py weekday 300` | COMPLETED | 00:12:48 | 0.213 | 3.74 | logs/slurm-ll-align6-wd-86321.out |
| 86326 | ll-align6-mo | `scripts/stage6_causal.py month 300` | COMPLETED | 00:21:24 | 0.357 | 4.18 | logs/slurm-ll-align6-mo-86326.out |

## CPU steps (login node, no GPU; ≤16 threads each)

| step | command | log |
|---|---|---|
| Stage 1 data | `scripts/stage1_build_data.py` | manifests/stage1_manifest.json |
| Stage 2 probes | `scripts/stage2_probes.py` | logs/stage2_all.log |
| Stage 2 implicit loop readout | `scripts/stage2_implicit_readout.py` | stdout |
| Stage 3 editors | `scripts/stage3_editors.py weekday month integer symbol` | logs/stage3_all.log |
| Stage 3 λ-grid sensitivity | `LOOPLENS_LAMGRID=1e-3,…,100 LOOPLENS_SEEDS=42 LOOPLENS_TAG=lamwide scripts/stage3_editors.py weekday month` | logs/stage3_lamwide.log |
| Stage 4 editor/reader fit | `scripts/stage4_fit.py weekday month symbol`; `… integer` | logs/stage4_fit.log, logs/stage4_fit_integer.log |
| Stage 5 geometry | `scripts/stage5_geometry.py` (restarted once after an SVD non-convergence; fixed with gesvd fallback) | logs/stage5.log |
| Stage 6 corpus | `scripts/stage6_build_corpus.py` | manifests/stage6_corpus_manifest.json |
| Stage 6 alignment fit + eval | `scripts/stage6_align_eval.py weekday month integer symbol` | logs/stage6_align.log |
| Summaries / figures | `scripts/run_all.sh analyze` | — |

## Failures and exclusions

* Job 86267: foreground `srun` from the login node hung at task launch (~10 min allocated, no work done); switched to `sbatch`.
* Stage 5 first attempt: `LinAlgError: SVD did not converge` (numpy gesdd) on P2 edit deltas; added scipy gesvd fallback, reran.
* Stage 0 test I first version compared `exit_threshold=None` against default; vacuous because config threshold = 1.0 overrides it; replaced by a manual weighted-mixture comparison.
* Stage 4 exclusions: queries whose counterfactual partner differs in token length / prefix up to the query token are excluded (`valid_pair`; counts in `stage4/test_info_*.json` → `n_valid_pairs`); clean-gated metrics use only items with both clean source and clean counterfactual correct (`eligible`).
* Stage 1 exclusions: none needed (prefix identical across classes in 100% of samples; see manifest).
* Stage 6 corpus: 13,408 of 14,908 scanned WikiText documents excluded for containing capitalised weekday/month names or template fragments.
