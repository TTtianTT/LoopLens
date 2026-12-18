# LoopLens — Pilot v1 Plan

**Shared Weights, Shared Semantics? Probing Cross-Iteration Alignment in Looped Transformers**

Status: exploratory pilot (NOT pre-registered confirmatory). Written 2026-12-18 before any model forward pass was run;
cost numbers below are pre-smoke-test estimates and are updated in §6 after the smoke test.

## 1. Environment (checked 2026-12-18)

| item | value |
|---|---|
| login node | `Jupyter` (2× P100, **not used for GPU work**) |
| GPU jobs | Slurm `B300q`, `--gres=gpu:1` (nodes node01–03, 8× B300 SXM6 each) |
| CPU analysis | login node, threads capped (OMP=8) |
| python env | `LoopLens/.venv` (no-pip venv layered on `/dataset1/zailong/envs/peft-sft-lab` via a `.pth`; base env not modified) |
| torch / CUDA | 2.11.0+cu128 / CUDA 12.8 build |
| transformers | **4.54.1** installed only inside `.venv` (model card requires `<4.56`); base env keeps 5.16.1 |
| tokenizers / hub | 0.21.4 / 0.36.2 (inside `.venv`) |
| extra | scipy 1.18.1, scikit-learn 1.10.0 (inside `.venv`) |
| model | `ByteDance/Ouro-1.4B` @ `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` (Apache-2.0), HF cache `/dataset1/zailong/cache/huggingface` |
| disk | /dataset1 30 TB free |
| git | local repo, remote `git@github.com:TTtianTT/LoopLens.git` (user-created, public, empty at start) |

## 2. Model facts (read from `modeling_ouro.py`, to be verified in Stage 0)

* 24 decoder layers (sandwich norm: `input_layernorm`, `input_layernorm_2`, `post_attention_layernorm`, `post_attention_layernorm_2`),
  looped `total_ut_steps=4` times with the **same** modules.
* After each loop: `hidden_states = self.norm(hidden_states)`; the **normed** state is appended to `hidden_states_list`
  **and is the input to the next loop**. So "post-norm of loop t" = input of loop t+1; "layer-24 output of loop t" = pre-norm.
* `early_exit_gate` (Linear d→1) gives per-loop exit probs; `OuroForCausalLM.forward` picks logits by
  `exit_at_step` > `exit_threshold` (config 1.0) > `use_weighted_exit`. We always pass `exit_at_step=3`, `use_cache=False`,
  `use_weighted_exit=False` → logits = `lm_head(post-norm of loop 4)`.
* Known B300 issue (from ESEP): cuDNN SDPA "No valid execution plans" → `torch.backends.cuda.enable_cudnn_sdp(False)`.

## 3. Representation sites

20 sites = loops {1,2,3,4} × {L6, L12, L18, L24(pre-norm), post-norm}. Token positions:
P1 = last token of the semantic word, P2 = last token of a fixed neutral suffix (identical across classes),
and for the implicit/codebook tasks the query token and the final (answer) position.
Loop-4 post-norm is a terminal readout control only (no downstream computation).

## 4. Stages and execution order (priority P0 → P4)

| prio | stage | content | compute |
|---|---|---|---|
| P0 | 0 | Ouro adapter (hooks with per-module call counters), tests A–J, `MODEL_AUDIT.md` | GPU, ~0.1 h |
| P1 | 1 | data: Weekday/Month/Integer/Symbols, ≥24 template families each, family-level split, implicit subset, manifest+hash | CPU |
| P1 | 2 | cross-iteration probes (ridge; logistic check), 4×4 post-norm then 20×20, preprocessing A–E, controls, seeds 42/43/44 | GPU extraction ~0.3 h, CPU |
| P1 | 3 | ridge-RRR editors per site, ranks {2,4,6,8,11,16,32}, methods 1–7 + scalar norm-matching, two-step edits | CPU |
| P2 | 4 | codebook lookup causal test (100 calibration worlds → fixed template → ≥300 test worlds), conditions 1–8, edit-survival trace | GPU ~1–2 h |
| P3 | 5 | geometry (shift, norms, cos, CKA, spectra, eff. rank, PR, principal angles, Procrustes) on 3 spaces | CPU |
| P3 | 6 | task-independent alignment from WikiText (filtered, doc-level split), A0–A6, delta-transfer editing, controls | GPU ~0.3 h, CPU |
| P4 | — | Integer/Symbols in causal test, layer-site editors, full rank sweep, extra alignment ranks | as budget allows |

Pre-specified decisions (fixed before seeing test results):
* Probe/editor hyper-parameters (ridge α, ridge-RRR λ) are chosen on the **validation** split only; ranks are never chosen on test.
* Codebook template: among a small set of candidate templates, pick the one with the highest mean of clean-source and
  clean-counterfactual accuracy on the 100 calibration worlds; ties → fewer tokens between query and answer. If 7-/12-way
  accuracy < 0.6 on calibration, degrade to 4-way, then 2-way lookup (all degradations logged).
* Editors for the causal test are trained on separate "editor-train" worlds (never calibration/test worlds).
* Recovery = (aligned − direct)/(native − direct); NA if native − direct < 0.05; never clipped.
* Bootstrap: ≥2000 resamples; cluster = template family (stage 2–3) or world (stage 4); paired for method differences.
* Seeds 42/43/44 = training-data subsampling seeds (model inference is deterministic; ridge probes are deterministic).

## 5. Reuse from ESEP (read-only; provenance in code headers)

* Ridge-RRR closed form via whitening `(Σ+λI)^{-1/2}` + SVD (`canonical_write_reachability_v1/fit.py`, branch `cc/paper-v7.2.1` @2c0ef278).
* Codebook design (codes `BCDEFGHJKLMNPQRSTUVWXYZ`, per-world random bijection, clean gates) from `round29/lib29.py`, adapted to a base LM prompt.
* Cluster/paired bootstrap pattern (`round27/lib11.py cluster_boot`, `round29/lib29.py boot2`).
* Rank reference points: Proposition 1 of ESEP paper (cyclic step needs rank N−1 → weekday 6, month 11).

## 6. Budget (cap 16 GPU-hours)

Pre-smoke estimate: total ≤ 4 GPU-h (1.4B model, ×4 loops, short prompts). Updated after smoke test — see `results/pilot_v1/budget.json`.

**Actual (2026-12-18, end of Pilot v1): 1.69 GPU-h over 13 Slurm jobs** (incl. 0.17 GPU-h lost to a hung foreground `srun`,
after which all GPU work went through `sbatch`). Per-job ledger: `results/pilot_v1/RUN_LOG.md`, `results/pilot_v1/budget.json`.

## 6b. Deviations from this plan (recorded after the fact)

* Bootstrap clustering for Stages 2–3 uses **test scenes** (nested in template families) instead of template families; with only
  8 unseen test families per domain, family-clustered CIs of native−direct are reported alongside as a sensitivity check (≈1.6× wider).
* Stage 3 λ grid {1e-4…1}: a wider grid up to 100 (seed 42, weekday+month) never selected λ > 1 and changed no result.
* Stage 3/4 editors and readers were fitted for post-norm and layer-12 sites only; P2 editors and layers 6/18/24 editors: NOT RUN.
* Stage 6 causal alignment (condition 8) run for weekday and month only (P4 for integer/symbol: NOT RUN).
* Added after seeing Stage 2 results (exploratory): per-loop lm_head readout for implicit prompts; Stage 4 failure taxonomy script.
Hard rules: one B300 at a time unless two independent jobs; every job writes resumable shards; GPU-hours from `sacct`.

## 7. Outputs

`MODEL_AUDIT.md`, `results/pilot_v1/*` (CSV + per-sample records), `figures/*.pdf|png`, `PILOT_V1_REPORT.md` (Chinese).
Large activations go to `cache/` (git-ignored).
