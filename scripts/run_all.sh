#!/bin/bash
# LoopLens Pilot v1 — unified entry point.
#   scripts/run_all.sh smoke            # Stage-0 audit on 1 B300 (sbatch) + CPU unit tests
#   scripts/run_all.sh stage N          # run one stage (GPU parts via sbatch, CPU parts locally)
#   scripts/run_all.sh analyze          # recompute all summaries + figures from saved results
#   scripts/run_all.sh budget           # GPU-hour ledger from sacct
#   scripts/run_all.sh v2 STEP          # Pilot v2 (see PILOT_V2_PLAN.md); STEP in:
#        smoke | prep | val | freeze | test | confirm | s7 | s9 | s10 | s11 | s12 | s13 | analyze | budget
#   scripts/run_all.sh v3 STEP          # Pilot v3 (see PILOT_V3_PLAN.md); STEP in:
#        smoke | prep | val | select | surface | explore | s17fit | binding | freeze | confirm | s19 | analyze | budget
#   scripts/run_all.sh v4 STEP          # Pilot v4 (see PILOT_V4_PLAN.md); STEP in:
#        smoke | explore | prep | freeze | confirm | analyze | budget
# GPU work is ALWAYS submitted through Slurm (B300q). Extraction steps are resumable: each writes a
# .done.json marker and is skipped when re-run; delete the marker (and the .npy) to recompute.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PY=".venv/bin/python -W ignore"
SB="sbatch --wait scripts/slurm/gpu_job.sbatch"

case "${1:-help}" in
  smoke)
    $PY -m pytest -q tests/
    sbatch --wait --job-name=ll-stage0 --time=00:30:00 scripts/slurm/gpu_job.sbatch scripts/stage0_audit.py
    $PY scripts/write_model_audit.py ;;
  stage)
    case "$2" in
      0) $SB scripts/stage0_audit.py && $PY scripts/write_model_audit.py ;;
      1) $PY scripts/stage1_build_data.py && sbatch --wait --job-name=ll-extract1 scripts/slurm/gpu_job.sbatch scripts/stage1_extract.py ;;
      2) $PY scripts/stage2_probes.py && $PY scripts/stage2_implicit_readout.py && $PY scripts/analyze_stage2.py ;;
      3) $PY scripts/stage3_editors.py && $PY scripts/analyze_stage3.py ;;
      4) sbatch --wait --job-name=ll-calib4 scripts/slurm/gpu_job.sbatch scripts/stage4_calibrate.py
         sbatch --wait --job-name=ll-ext4 scripts/slurm/gpu_job.sbatch scripts/stage4_extract_train.py
         $PY scripts/stage4_fit.py weekday month symbol integer
         for d in weekday month symbol integer; do sbatch --wait --job-name=ll-test4-$d scripts/slurm/gpu_job.sbatch scripts/stage4_test.py $d 300; done
         $PY scripts/analyze_stage4.py && $PY scripts/analyze_failure_types.py ;;
      5) $PY scripts/stage5_geometry.py ;;
      6) $PY scripts/stage6_build_corpus.py
         sbatch --wait --job-name=ll-ext6 scripts/slurm/gpu_job.sbatch scripts/stage6_extract.py
         $PY scripts/stage6_align_eval.py
         for d in weekday month; do sbatch --wait --job-name=ll-align6-$d scripts/slurm/gpu_job.sbatch scripts/stage6_causal.py $d 300; done
         $PY scripts/analyze_stage56.py ;;
      *) echo "unknown stage $2"; exit 1 ;;
    esac ;;
  analyze)
    $PY scripts/analyze_stage2.py; $PY scripts/analyze_stage3.py; $PY scripts/analyze_stage4.py; $PY scripts/analyze_failure_types.py
    $PY scripts/analyze_stage56.py; $PY scripts/write_model_audit.py; $PY scripts/write_run_log.py ;;
  budget) $PY scripts/budget.py ;;
  v2)
    # Pilot v2. GPU steps go through sbatch (B300q, 1 GPU). Each step is resumable (per-group parquet / cached states).
    SBV="sbatch --wait --output=logs/v2/slurm-%x-%j.out scripts/slurm/gpu_job.sbatch"
    mkdir -p logs/v2
    case "${2:-}" in
      smoke)   $SBV scripts/v2_smoke.py ;;
      prep)    $PY scripts/v2_prep.py ;;                                       # CPU: loop stats, class-mean deltas, std readers
      val)     for d in weekday month symbol; do $SBV scripts/v2_stage8_transplant.py val $d; done ;;
      freeze)  $PY scripts/v2_freeze_config.py && $PY scripts/v2_confirm_manifest.py ;;   # writes configs/pilot_v2_stage8.json
      test)    for d in weekday month symbol; do $SBV scripts/v2_stage8_transplant.py run $d test 300; done
               $SBV scripts/v2_stage8_transplant.py clean integer test 300 ;;
      confirm) for d in weekday month symbol; do $SBV scripts/v2_stage8_transplant.py run $d confirm2 300; done   # run ONCE
               $SBV scripts/v2_stage8_transplant.py clean integer confirm2 300 ;;
      s7)      $PY scripts/v2_stage7_audit.py && $PY scripts/v2_analyze_misc.py 7 ;;
      s9)      for d in weekday month; do
                 $SBV scripts/v2_stage9_lexical.py calib $d; $SBV scripts/v2_stage9_lexical.py calibB $d
                 $SBV scripts/v2_stage9_lexical.py calibC $d; $PY scripts/v2_stage9_lexical.py fit $d A,C
                 $SBV scripts/v2_stage9_lexical.py test $d A,C; done
               $PY scripts/v2_analyze_misc.py 9 ;;
      s10)     $SBV scripts/v2_stage10_layerwise.py && $PY scripts/v2_analyze_stage10_11.py 10 ;;
      s11)     $SBV scripts/v2_stage11_jacobian.py && $PY scripts/v2_analyze_stage10_11.py 11 ;;
      s12)     $SBV scripts/v2_stage12_dense.py prep && $PY scripts/v2_stage12_dense.py fit
               $SBV scripts/v2_stage12_dense.py test && $PY scripts/v2_analyze_misc.py 12 ;;
      s13)     for d in weekday month symbol; do $PY scripts/v2_stage13_shared.py fit $d; $SBV scripts/v2_stage13_shared.py test $d; done
               $PY scripts/v2_analyze_misc.py 13 ;;
      analyze) $PY scripts/v2_analyze_stage8.py; $PY scripts/v2_stage7_audit.py
               $PY scripts/v2_analyze_misc.py 7 9 12 13; $PY scripts/v2_analyze_stage10_11.py 10 11 ;;
      budget)  $PY scripts/v2_analyze_misc.py budget ;;
      *) sed -n 8,9p "$0"; exit 1 ;;
    esac ;;
  v3)
    # Pilot v3. GPU steps via sbatch (B300q, 1 GPU); CPU steps locally. `confirm` runs ONCE, after `freeze` + git commit.
    SBV="sbatch --wait --output=logs/v3/slurm-%x-%j.out scripts/slurm/gpu_job.sbatch"
    mkdir -p logs/v3
    case "${2:-}" in
      smoke)   $PY -m pytest -q tests/test_v3.py && $SBV scripts/v3_codebook.py smoke weekday ;;
      prep)    $PY scripts/v3_prep.py ;;                                           # CPU: PCA subspaces, kappa, WikiText scalars
      val)     for d in weekday month symbol; do $SBV scripts/v3_codebook.py val $d; done ;;
      select)  $PY scripts/v3_select_scalar.py ;;                                  # primary unlabeled scalar (validation only)
      surface) for d in weekday month symbol; do $SBV scripts/v3_codebook.py surface $d 32; done
               $PY scripts/v3_analyze_surface.py ;;
      s17fit)  for d in weekday month symbol; do $PY scripts/v3_stage17_fit.py $d; done ;;
      explore) for d in weekday month symbol; do $SBV scripts/v3_codebook.py explore $d 60; done
               for s in s14 s16 s17; do $PY scripts/v3_analyze.py $s explore; done ;;
      binding) $SBV scripts/v3_binding.py calib && $SBV scripts/v3_binding.py screen2 && $PY scripts/v3_binding.py fit
               $SBV scripts/v3_binding.py run bcalib 100 configs/pilot_v3_binding_explore.json ;;
      freeze)  $PY scripts/v3_freeze.py && $PY scripts/v3_confirm_manifest.py B2 4 ;;   # then: git commit, before confirm
      confirm) for d in weekday month symbol; do $SBV scripts/v3_codebook.py confirm $d; done
               $SBV scripts/v3_binding.py run bconfirm3 300 configs/pilot_v3_confirm.json ;;
      s19)     $SBV scripts/v3_stage19.py o26prep && $PY scripts/v3_stage19.py o26fit
               $SBV scripts/v3_stage19.py o26run && $SBV scripts/v3_stage19.py qwen && $PY scripts/v3_stage19.py analyze ;;
      analyze) for s in s14 s16 s17; do $PY scripts/v3_analyze.py $s explore; $PY scripts/v3_analyze.py $s confirm; done
               $PY scripts/v3_analyze.py s18; $PY scripts/v3_analyze_surface.py; $PY scripts/v3_stage19.py analyze
               $PY scripts/v3_stage17_function.py; $PY scripts/v3_analyze.py consistency; $PY scripts/v3_report_tables.py ;;
      budget)  $PY scripts/v3_budget.py ;;
      *) sed -n 10,11p "$0"; exit 1 ;;
    esac ;;
  v4)
    # Pilot v4. GPU steps via sbatch (B300q, 1 GPU); CPU steps locally. `confirm` runs ONCE, after `freeze` + git commit.
    SBV="sbatch --wait --output=logs/v4/slurm-%x-%j.out scripts/slurm/gpu_job.sbatch"
    mkdir -p logs/v4
    case "${2:-}" in
      smoke)   $PY -m pytest -q tests/test_v4.py && $SBV scripts/v4_codebook.py smoke weekday && $SBV scripts/v4_jacobian.py smoke weekday ;;
      explore) for d in weekday month; do $SBV scripts/v4_codebook.py explore $d 64; $SBV scripts/v4_jacobian.py explore $d 32; done
               $SBV scripts/v4_o26.py prep
               for d in weekday month; do $SBV scripts/v4_o26.py explore $d 64; done
               $PY scripts/v4_analyze.py explore all && $PY scripts/v4_report_tables.py explore ;;
      prep)    $PY scripts/v4_confirm_manifest.py
               for d in weekday month symbol; do $SBV scripts/v4_codebook.py prep $d; done ;;   # confirm4 clean states (no interventions)
      freeze)  $PY scripts/v4_freeze.py '[[1, 3], [3, 1]]' 300 ;;                           # then: git commit, before confirm
      confirm) $SBV scripts/v4_codebook.py confirm weekday s20,s21,s22
               $SBV scripts/v4_codebook.py confirm month s20 && $SBV scripts/v4_codebook.py confirm month s21,s22
               $SBV scripts/v4_codebook.py confirm symbol s20
               for d in weekday month; do $SBV scripts/v4_o26.py confirm $d; $SBV scripts/v4_jacobian.py confirm $d; done ;;
      analyze) $PY scripts/v4_analyze.py explore all && $PY scripts/v4_analyze.py confirm all
               $PY scripts/v4_analyze.py confirm consistency && $PY scripts/v4_report_tables.py explore && $PY scripts/v4_report_tables.py confirm ;;
      budget)  $PY scripts/v4_budget.py ;;
      *) sed -n 12,13p "$0"; exit 1 ;;
    esac ;;
  *) sed -n 2,13p "$0" ;;
esac
