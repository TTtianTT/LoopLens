# LoopLens

**Shared Weights, Shared Semantics? Probing Cross-Iteration Alignment in Looped Transformers**

Exploratory pilot (v1) on `ByteDance/Ouro-1.4B` (24 shared layers × 4 loops). Question: does weight
sharing across loops imply a shared semantic coordinate system, so that linear probes and low-rank
semantic editors trained in one loop work in another?

* Plan: [`PLAN.md`](PLAN.md) · Model anatomy & hook audit: [`MODEL_AUDIT.md`](MODEL_AUDIT.md)
* Report (Chinese): [`PILOT_V1_REPORT.md`](PILOT_V1_REPORT.md)
* Results: `results/pilot_v1/stage{0..6}/` · Figures: `figures/` (PDF + PNG)

## Layout

```
src/looplens/
  models/       loop_hooks.py (per-module call-counting hooks; replace/add/fn edits; captures), ouro_adapter.py
  data/         templates.py, build.py (Stage-1 domains, family-level split), codebook.py (Stage-4 worlds), load.py
  extraction/   batched state extraction to float32 memmaps (resumable)
  probes/       closed-form ridge one-vs-rest probes, preprocessing A–E
  editors/      exact reduced-rank ridge regression editors (tests/test_rrr.py)
  interventions/ batched codebook intervention runner and scoring
  geometry/     CKA, spectra, principal angles, Procrustes
  alignment/    A0–A6 cross-loop alignment maps (tests/test_align.py)
  evaluation/   cluster/paired bootstrap, unified plotting style
scripts/        stage0_audit.py … stage6_causal.py, analyze_*.py, run_all.sh, slurm/gpu_job.sbatch
tests/          toy looped network hook tests (J), RRR optimality, alignment maps
data/, manifests/  generated datasets + manifests with hashes (activations live in cache/, git-ignored)
```

## Environment

`.venv` is a pip-less venv layered on `/dataset1/zailong/envs/peft-sft-lab` (torch 2.11 + CUDA 12.8) through a
`.pth` file, with `transformers==4.54.1` (the Ouro model card requires `<4.56`), scipy and scikit-learn installed
only inside `.venv`. See `requirements.txt`. Model: `ByteDance/Ouro-1.4B@574fa66cb8bf5abdc979642d01cf2b79b16bfab1`.

## Running

All GPU work goes through Slurm (`B300q`, one GPU); never on the login node.

```bash
scripts/run_all.sh smoke        # unit tests + Stage-0 audit (sbatch) -> MODEL_AUDIT.md
scripts/run_all.sh stage 1      # data + extraction      (stages 0–6 available)
scripts/run_all.sh analyze      # regenerate every summary table and figure from saved results
scripts/run_all.sh budget       # GPU-hour ledger (sacct) -> results/pilot_v1/budget.json
```

Resume: every extraction writes `<file>.done.json`; re-running a stage skips completed parts.

## Provenance

Components adapted (read-only) from the ESEP project (`encrypted_semantic_editing_pilot`, branch
`cc/paper-v7.2.1`, commit `2c0ef278`): whitened ridge-RRR closed form (`canonical_write_reachability_v1/fit.py`),
codebook world design and code alphabet (`round29/lib29.py`), cluster/paired bootstrap pattern
(`round27/lib11.py`, `round29/lib29.py`), the B300 cuDNN-SDPA workaround and the rank-(N−1) reference points
(ESEP Proposition 1). No homomorphic-encryption code is used. Alignment corpus: WikiText-103 (CC BY-SA 3.0).
