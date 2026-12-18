# LoopLens — Pilot v2 Plan

Branch `cc/pilot-v2` (from Pilot v1 commit `9efc327`). Written 2026-12-18 **before** any v2 forward pass.
Status: exploratory diagnosis + one frozen confirmation run. v1 code, results, report and caches are not modified;
all v2 outputs go to `results/pilot_v2/`, `cache/pilot_v2/`, `figures/v2/`, `logs/v2/`.

## 0. What v1 left open

v1 found good cross-loop probe transfer but much worse causal transfer of editors. Loop 1 was a geometric outlier.
Weekday L1→L3 transfer reached only 21.6%, a scalar partly fixed L2→L1, overwriting was rare, and unsupervised
alignment did no better than a scalar. All of these are exploratory. v2 asks *where* direct transfer fails:

* editor input mismatch;
* editor output mismatch;
* downstream sensitivity;
* or incompatibility of the true counterfactual delta itself.

## 1. Hypotheses (each may be partly true; none is assumed)

| id | hypothesis | operational test |
|---|---|---|
| H-in | the source editor fails because it is fed target-loop states | C3 (source delta computed on source state) ≫ C2 (source editor on target state) |
| H-learn | the learned editor misses the transferable part of the true update | C4 (true source delta) ≫ C3 |
| H-compat | the true counterfactual delta of loop i is itself not a valid update at loop j | C5 (target full patch) ≫ C4, and C7 (norm-matched) does not close the gap |
| H-scale | update magnitude, not direction, is what differs | C7 or a validation-chosen scalar (C12) closes most of C5 − C4 |
| H-lex | v1's readable-but-not-writable split exists only for explicit lexical tokens | Stage 9 (neutral suffix / implicit lookup) removes the split |
| H-L1 | loop 1 computes differently from loops 2–4 beyond scale, mean and input-embedding effects | Stage 10 controls (centred, RMS-normalised, matched update norms, natural text) keep loop 1 apart |
| H-grad | the downstream gradient at the target loop explains which deltas work | Stage 11 first-order prediction vs actual margin change; cos(g, δ) at matched ‖δ‖ |

## 2. Data and splits

| set | namespace | worlds / domain | use |
|---|---|---|---|
| calibration (v1) | `calib` 0–99 | 100 | template/position choices for new tasks only (Stage 9) |
| editor-train (v1) | `edtrain` 0–191 | 192 | fit editors, readers, class-mean deltas, unlabeled loop statistics |
| validation (v1) | `edtrain` 192–239 | 48 | λ/α selection, scalar baseline C12, shared-editor λ |
| v1 test (exploratory) | `test` 0–299 | 300 | Stage 7 audit, Stage 8 exploration. **Already used to generate hypotheses; never called confirmatory** |
| Jacobian diagnostic | `jacdiag` 0–95 | 96 | Stage 11 only |
| **v2 confirmation** | `confirm2` 0–299 | 300 | Stage 8, run once with the frozen configuration (§5). No tuning, site/rank/method choice, or filtering on it |

The confirmation worlds come from a new namespace string, so their RNG seeds differ. A manifest
(`manifests/pilot_v2_confirm_manifest.json`) stores world ids, mappings, row orders and a hash. Any confirmation
world whose (mapping, row order) duplicates a calib/edtrain/test world is reported (and excluded if one is found).

Main domains: weekday, month. Symbol is the arbitrary-mapping control. Integer is reported separately and never pooled.

## 3. Stages

**Stage 7 — v1 claim audit (CPU + one clean-state GPU pass).**
* Rebuild v1's 72-comparison "Case B" table exactly as v1 computed it, and list every row.
* Check format, position, examples, preprocessing, loop/site and double counting.
* Then build the matched table on the same codebook test worlds. Readers are trained on clean edtrain states at loop i
  and evaluated on clean test states at loop j, at the same query token, site, worlds and items as the editors.
* Reader evaluations: reader_j on h_j, reader_i on h_j, reader_j on h_j′ (true counterfactual),
  reader_j on edited h_j (native/direct), plus the downstream causal lookup.
* Reader preprocessing:
  * A raw;
  * B source-only standardisation;
  * C target-loop centring (unlabeled target mean);
  * D target standardisation (unlabeled target mean/std).
* C and D use target statistics and are compared only with editors calibrated by the same statistics
  (C2-ctr, C2-std), never with raw direct transfer.

**Stage 8 — delta transplantation (core).** Sites: post-norm and relative layer 12. Pairs: the 6 ordered pairs among
loops 1–3, plus same-loop references. Domains: weekday, month, symbol.

| cond | state injected at target loop j | type |
|---|---|---|
| C0 | h_j | control |
| C1 | h_j + δ_j(h_j) | native (supervised, target loop) |
| C2 | h_j + δ_i(h_j) | direct transfer (no target info) |
| C2-ctr / C2-std | δ_i applied after mapping h_j to loop-i mean / mean+std (unlabeled target stats), δ mapped back | unlabeled calibration |
| C3 | h_j + δ_i(h_i) | predicted delta transplant (needs the source-loop state of the same input) |
| C4 | h_j + (h_i′ − h_i) | **oracle** source delta |
| C5 | h_j′ | **oracle** target full patch (must equal v1 full patch) |
| C6 | C3 rescaled to ‖δ_j(h_j)‖ | diagnostic (uses target editor norm) |
| C7 | C4 rescaled to ‖h_j′ − h_j‖ | **oracle** diagnostic |
| C8 | h_j + random direction, norm ‖h_j′ − h_j‖ | control |
| C9 | h_j + (h_i′ − h_i) from another world, same source and target classes | semantic delta, other context |
| C10 | h_j + (h_i(c″) − h_i(c)), c″ ≠ succ(c), same world | specificity control (also logs hits on code(c″)) |
| C11 | h_j + mean_edtrain[h_i′ − h_i ∣ class c] | supervised class-mean delta (edtrain only) |
| C12-pred / C12-orc | h_j + α·δ_i(h_i) / h_j + α·(h_i′ − h_i), one α per (domain, site group, pair) | α chosen on validation worlds |

C12 uses the α grid {0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4} and picks the α with maximal causal success.

Per-run metrics:
* unconditional and eligible success;
* local decoding (reader_j);
* target probability, target − source margin;
* ‖δ‖, cos to δ_j(h_j), cos to h_j′ − h_j;
* relative L2 error ‖h_new − h_j′‖ / ‖h_j′ − h_j‖;
* source retention, unrelated-answer rate.

Paired contrasts (world-cluster bootstrap, 2000 resamples): C3 − C2, C4 − C3, C5 − C4, C7 − C4, C12 − C4.
These are operational diagnostics, not an additive causal decomposition. Factor-swapping (U_i V_jᵀ) is **not** done.

**Stage 9 — lexical controls (weekday first, month if budget).**
* Task A, neutral suffix: "Codebook … The selected day is X. Its code is". Edit a fixed token after X whose
  token id is identical across classes.
* Task B, implicit lookup: "Codebook … Today is X. The code for {tomorrow | yesterday | the day after tomorrow} is".
  Three operations and three phrasings; the target class never appears in the query; each code appears once in the table.
* Order of checks:
  1. clean accuracy on calibration worlds; if below 0.6, reduce to 4-way or 2-way and log the original failure;
  2. single-position oracle patch at each candidate position;
  3. the position rule is fixed in advance (below);
  4. edtrain extraction → editors/readers → test.
* Position rule: use the candidate whose loop-2 post-norm oracle patch success on calibration worlds is highest.
  A position qualifies only if that success is ≥ 0.5; otherwise the single-position result is INCONCLUSIVE,
  and a multi-position suffix patch is reported as a diagnostic.
* Reported: input-embedding baseline, cross-loop reader transfer, native, direct, source oracle delta,
  target oracle patch, causal success.

**Stage 10 — layerwise dynamics.**
* States: all 4 × 24 layer outputs + 4 post-norm states + embedding, for fixed samples of WikiText (v1 corpus,
  align-val documents), weekday, month and symbol (Stage-1 sentences, P1 and P2).
* Metrics:
  * norm, update norm, relative update, cos(in, out);
  * cross-loop same-layer update cosine, raw and centred;
  * effective rank, top-1 singular-value energy;
  * class-centre and counterfactual-delta subspace angles.
* Controls: raw / centred / RMS-normalised states, matched update norms, and block update vs loop-boundary norm (separate).
* Computed in-job on GPU; only summaries are saved.

**Stage 11 — Jacobian.**
* Weekday and month; pairs L1→L3, L3→L1, L2→L3; post-norm; 96 `jacdiag` worlds.
* g_j = ∂[logit(target code) − logit(source code)] / ∂h_j, via autograd through the real remaining computation.
  An FP32 model copy is used; parameters are frozen; only the inserted state requires grad.
* Checks: finite gradients, identity-forward consistency vs BF16, finite differences on a subset, BF16-vs-FP32 gradient.
* Seven delta types × α ∈ {0, .25, .5, .75, 1, 1.5, 2}.
* Path-integrated gradient on a subset if the first-order prediction fails at α = 1.

**Stage 12 — dense reference.**
* Qwen2.5-1.5B (downloaded once into the shared HF cache). Its depth is split into quarters; the
  residual stream at quarter boundaries plays the role of loop boundaries, and mid-quarter layers play relative layer 12.
* Weekday codebook only, with in-format calibration first.
* Measures: probe transfer, direct editor transfer and oracle delta transplant, norms, update cosine.
* Reference only: the models are not matched in size, depth or training.

**Stage 13 — shared editors (P2).**
* Editors compared:
  1. loop-specific;
  2. shared over loops 1–3;
  3. shared over loops 2–3;
  4. loop-1 editor + shared 2–3;
  5. shared editor with per-loop centring and scale;
  6. matched-capacity shared editor with rank 2(N−1).
* Matched controls: total pairs, worlds, per-loop shares and rank per editor.
* Parameter counts and statistics are reported. Test: causal success at loops 1–3 on v1 test worlds.

## 4. Statistics

* World-cluster bootstrap, ≥ 2000 resamples, seed 3101; method differences paired on the same worlds.
* v1 test worlds and v2 confirmation worlds are reported separately.
* Percentages: differences in percentage points, with raw rates, CIs and n.
* Aggregated correlations are descriptive.
* Method classes are labelled: unsupervised, unlabeled-calibration, supervised, oracle, diagnostic, control.

## 5. Freeze rule for confirmation

* The Stage 8 condition set, sites, pairs, ranks (N−1), λ (validation), α (validation) and metrics are fixed in
  `configs/pilot_v2_stage8.json` before the confirmation job is submitted.
* The confirmation job reads only that file. It is run once.

## 6. Decision cases (exploratory)

* **A:** C3 significantly above C2 and near native → input mismatch is the main problem.
* **B:** C3 still poor and C4 near native → the learned editor misses the transferable update.
* **C:** C4 significantly below C5, C7 still ≥ 20 pp below C5, in ≥ 2 domains or a non-lexical task →
  true deltas are not loop-compatible.
* **D:** C7 or the C12 scalar recovers most of C5 − C4 → magnitude matters more than direction.
* **E:** Loop 1 stays special after centring, normalisation and natural-text controls.
* **F:** the matched reader/editor split vanishes, or exists only for explicit lexical tokens → re-evaluate the project.

## 7. Budget (new cap 6 GPU-h; v1 used 1.69)

* Pre-smoke estimate: Stage 7/8 test ≈ 0.6 h; confirmation ≈ 0.6 h; Stage 9 ≈ 0.2 h; Stage 10 ≈ 0.1 h;
  Stage 11 ≈ 0.3 h; Stage 12 ≈ 0.3 h; Stage 13 ≈ 0.2 h; total ≈ 2.3 GPU-h.
* Smoke test first; recorded throughput in `results/pilot_v2/budget_v2.json`.
* All GPU work via `sbatch` on B300q, 1 GPU per job, no foreground `srun`.
* CPU analysis on the login node, at most 16 threads.
* New disk < 30 GB (clean states at 8 sites only; Stage 10 keeps only summaries).

Priority if budget or time runs short: P0 (Stages 7, 8, confirmation) → P1 (Stages 9, 10, 11) → P2 (Stages 12, 13).

## 8. Deviations logged during execution (appended after the runs; §1–7 above are unchanged)

| # | stage | planned | done instead | why | effect on claims |
|---|---|---|---|---|---|
| 1 | 9 | Task B (implicit codebook lookup), degraded to 4-way / 2-way if clean accuracy < 0.6 | Task B failed at every width (weekday 7-way 6.3%, 4-way 27% vs chance 25%, 2-way 51% vs 50%; month similar) → reported **INCONCLUSIVE**. Added **Task C** (no codebook): "[lead-in] Today is X. {Tomorrow / Yesterday / The day after tomorrow} is" scored over the class words | Ouro-1.4B cannot compose "op(X) → look up the code" in one step | Task C is a non-codebook, operation-on-X control; it is not the implicit-lookup test the brief asked for |
| 2 | 9 | edit one neutral suffix token | no candidate neutral position qualified (loop-2 post-norm oracle patch ≤ 35%, mostly 0%; multi-position suffix patch ≤ 1.4% for Task A) → single-position neutral-token editing **INCONCLUSIVE**; causal tests reported at X (lexical) and at the pre-registered fallback position for completeness | the answer is not routed through any single later token at one loop | H-lex cannot be tested with single-position edits in this model/task |
| 3 | 10 | FP64 SVD/CKA | FP32 (TF32 off) after the first job (86389) produced no output in 8 min and was cancelled | throughput | ≤ 1e-5 relative differences; job 86389 counted in the GPU ledger |
| 4 | 12 | quarter-boundary sites as "loop" analogues | also report that Qwen's quarter-3 sites (layers 18, 21) are not causal mediators at the query token (native and target patch < 80%); pooled Qwen numbers use only valid targets | the dense model moves the answer off the query token earlier | reference only |
| 5 | 13 | test on v1 test worlds | v1 test worlds, post-norm sites, loops 1–3 only (no L12, no confirmation run) | budget/time; Stage 13 is P2 and exploratory | no Stage-13 claim is confirmatory |
| 6 | 8 | — | added a descriptive flag `direct_failed` (native − C2 ≥ 10 pp) next to the plan's Case A rule, because Case A also fires when C2 is already at ceiling | reporting clarity | case counts are reported both ways |
| 7 | 7 | — | Stage-8 per-run parquet files (~175 MB) are kept out of git (sha256 manifest); a per-world parquet with all metrics is committed instead | repository size | all Stage-8 tables are recomputable from the per-world file (`tests/test_v2_tables.py`) |
