# LoopLens

**Shared Weights, Shared Semantics? Probing Cross-Iteration Alignment in Looped Transformers**

Exploratory pilot (v1) on `ByteDance/Ouro-1.4B` (24 shared layers × 4 loops). Question: does weight
sharing across loops imply a shared semantic coordinate system, so that linear probes and low-rank
semantic editors trained in one loop work in another?

* Plan: [`PLAN.md`](PLAN.md) · Model anatomy & hook audit: [`MODEL_AUDIT.md`](MODEL_AUDIT.md)
* Report (Chinese): [`PILOT_V1_REPORT.md`](PILOT_V1_REPORT.md)
* Results: `results/pilot_v1/stage{0..6}/` · Figures: `figures/` (PDF + PNG)

**Pilot v2** (branch `cc/pilot-v2`): audit of the v1 "readable but not writable" claim, delta transplantation
(where does cross-loop editor transfer fail?), lexical controls, loop-1 layerwise dynamics, Jacobian responses, a
dense-Transformer reference and shared editors.

* Plan (written before any v2 run, incl. logged deviations): [`PILOT_V2_PLAN.md`](PILOT_V2_PLAN.md)
* Report (Chinese): [`PILOT_V2_REPORT.md`](PILOT_V2_REPORT.md) · run log + GPU ledger: `results/pilot_v2/RUN_LOG.md`, `budget_v2.json`
* Frozen confirmation config: `configs/pilot_v2_stage8.json` · confirmation-world manifest: `manifests/pilot_v2_confirm_manifest.json`
* Results: `results/pilot_v2/` (Stage 7 `v1_claim_audit.md`, `matched_probe_editor.csv`; Stage 8 `delta_transplant_*`;
  `stage9/` … `stage13/`) · Figures: `figures/v2/` (PDF + PNG)
* Code: `src/looplens/v2/` (fast batched interventions, lexical tasks, dense adapter), `scripts/v2_*.py`;
  entry point `scripts/run_all.sh v2 <step>`

**Pilot v3** (branch `cc/pilot-v3`): is cross-loop functional compatibility explained by cosine and norm? Cosine-
and norm-matched random controls (Stage 14), the norm–angle response surface (15), unlabeled magnitude calibration
against fairly calibrated natives (16), shared editors on new worlds (17), a context-dependent binding task (18) and
cross-model evidence (Ouro-2.6B, Qwen reference; 19).

* Plan (written before any v3 run, with dated amendments): [`PILOT_V3_PLAN.md`](PILOT_V3_PLAN.md)
* Report (Chinese): [`PILOT_V3_REPORT.md`](PILOT_V3_REPORT.md) · run log + GPU ledger: `results/pilot_v3/RUN_LOG.md`, `budget.json`
* Frozen confirmation config (hash-verified by every confirmation job): `configs/pilot_v3_confirm.json` ·
  world manifest: `manifests/pilot_v3_confirm_manifest.json`
* Results: `results/pilot_v3/stage14…stage19/` (each with `explore/` and `confirm/` where applicable) · Figures: `figures/v3/`
* Code: `src/looplens/v3/` (matched-control constructions, world-bootstrap statistics, binding task, freeze/verify),
  `scripts/v3_*.py`; entry point `scripts/run_all.sh v3 <step>`; tests `tests/test_v3.py`

**Pilot v4** (branch `cc/pilot-v4`): does the real-source-delta advantage survive radial matching, and what does the
orthogonal component carry? Radial-matched controls that also match ⟨δ,h⟩, ⟨δ,t⟩ and the post-edit state geometry (Stage 20),
erase / write / transition donor factorial (21), cross-world composition on held-out class edges (22), readout-relevant
(Jacobian) subspaces (23) and an independent Ouro-2.6B confirmation (24).

* Plan (written before any v4 run, with pre-freeze amendments): [`PILOT_V4_PLAN.md`](PILOT_V4_PLAN.md)
* Report (Chinese): [`PILOT_V4_REPORT.md`](PILOT_V4_REPORT.md) · run log + GPU ledger: `results/pilot_v4/RUN_LOG.md`, `budget.json`
* Frozen confirmation config: `configs/pilot_v4_confirm.json` · world manifest: `manifests/pilot_v4_confirm_manifest.json`
* Results: `results/pilot_v4/{explore,confirm}/stage20…stage24/`, `report_tables.md` · Figures: `figures/v4/` (+ `explore/`)
* Code: `src/looplens/v4/` (radial double matching, U ∩ S⊥ sampling, Stage 21/22 designs, run accumulator with BF16 /
  RMSNorm geometry), `scripts/v4_*.py`; entry point `scripts/run_all.sh v4 <step>`; tests `tests/test_v4.py`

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
scripts/run_all.sh v2 test      # Pilot v2 steps: smoke prep val freeze test confirm s7 s9 s10 s11 s12 s13 analyze budget
scripts/run_all.sh v2 analyze   # regenerate every v2 table/figure from results/pilot_v2 (+ cache for Stage 7/12)
scripts/run_all.sh v3 analyze   # regenerate every v3 table/figure (needs the git-ignored per-run parquets)
scripts/run_all.sh v4 analyze   # regenerate every v4 table/figure (needs the git-ignored per-run parquets)
```

Pilot v2 per-run Stage-8 parquet files (~175 MB) are not in git; `results/pilot_v2/stage8/RUNS_MANIFEST.json`
lists their sha256, and `delta_transplant_per_world.parquet` (committed) holds every per-world metric needed to recompute
the Stage-8 tables (`tests/test_v2_tables.py`).

Resume: every extraction writes `<file>.done.json`; re-running a stage skips completed parts.

## Provenance

Components adapted (read-only) from the ESEP project (`encrypted_semantic_editing_pilot`, branch
`cc/paper-v7.2.1`, commit `2c0ef278`): whitened ridge-RRR closed form (`canonical_write_reachability_v1/fit.py`),
codebook world design and code alphabet (`round29/lib29.py`), cluster/paired bootstrap pattern
(`round27/lib11.py`, `round29/lib29.py`), the B300 cuDNN-SDPA workaround and the rank-(N−1) reference points
(ESEP Proposition 1). No homomorphic-encryption code is used. Alignment corpus: WikiText-103 (CC BY-SA 3.0).
