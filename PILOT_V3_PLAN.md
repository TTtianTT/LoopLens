# LoopLens — Pilot v3 Plan

Branch `cc/pilot-v3` (from Pilot v2 result commit `9b5a688`). Written 2026-12-19 **before** any v3 forward pass.
v1/v2 code, results, reports and caches are not modified; v3 outputs go to `results/pilot_v3/`, `cache/pilot_v3/`,
`figures/v3/`, `logs/v3/`. Model: `ByteDance/Ouro-1.4B@574fa66` (BF16, 4 loops, `exit_at_step=3`, `use_cache=False`).

## 0. Starting point and what v3 must not assume

v2 (confirmation set, frozen config) showed:
* a norm-matched source oracle delta (C7) succeeds in all 36 confirmation comparisons (≥ 95.4%);
* yet cos(source delta, target delta) is only 0.49–0.89;
* direct-transfer failure decomposes operationally into editor-input mismatch and delta magnitude;
* C12p (validation scalar) is within 2.3 pp of native.

v2 did **not** test whether C7's success needs the real direction at all. A cosine-0.5 vector at the right norm may succeed
for *any* orthogonal component. v2's random control (C8) matched only the norm, at cosine ≈ 0. It also left open:
* whether the "magnitude" fix can be made label-free;
* whether native editors were handicapped by ridge shrinkage that C12p silently corrected;
* whether shared editors hold on fresh worlds;
* whether anything survives outside lexical query tokens.

v3 treats all of these as open. Prior narratives ("readable but not writable", "loop 1 is special",
"magnitude matters more than direction") are hypotheses to re-test, not claims to defend.

## 1. Research questions → operational tests

| RQ | question | primary test | stage |
|---|---|---|---|
| RQ1 | does functional compatibility exceed what cosine + norm explain? | C (= v2 C7) vs E (cosine-and-norm-matched isotropic random), J (covariance-matched), K (semantic-subspace-matched), H (sign-flipped orthogonal part), G (projection only) | 14 |
| RQ2 | what is the success surface over (magnitude α, cosine c), and is the semantic orthogonal direction special at equal (α, c)? | grid α × c with isotropic / covariance / semantic orthogonal components; held-out-world explanatory models M0–M5 | 15 |
| RQ3 | can a task-independent scalar recover cross-loop editor transfer? | C3 × α_unlabeled vs fairly calibrated native (N0/N1/N2) and C12p | 16 |
| RQ4 | can one shared editor replace loop-specific editors? | M1–M10 on fresh worlds, two sites, capacity/budget controls, leave-one-loop-out | 17 |
| RQ5 | does compatibility extend beyond lexical identity? | context-dependent entity binding (identical query tokens, answer set by earlier bindings) | 18 |
| — | does the pattern replicate in another model? | Ouro-2.6B (exploratory); Qwen2.5-1.5B C7 − cosine-matched random (reference) | 19 |

## 2. Data and splits

| set | namespace / range | worlds per domain | use |
|---|---|---|---|
| editor-train | `edtrain` 0–191 | 192 | fit editors, covariances/subspaces for J/K, κ de-shrinkage, Stage 17 editors |
| validation | `edtrain` 192–239 | 48 | λ choice; v2 C12p/N1 scalars (already frozen in `configs/pilot_v2_stage8.json`); **selection of the single primary unlabeled scalar (Stage 16)** |
| exploration | `test` 0–59 (v1 test) | 60 | Stage 14/16/17 exploration. Used in v1/v2; never called confirmatory (cut from 100 after the smoke-test throughput, before any exploration run) |
| response-surface diagnostic | `test` 0–31 | 32 | Stage 15 grid (subset of exploration) |
| unlabeled text | WikiText-103 align-train docs 0–1199 × 16 tokens (v1 Stage 6 cache) | — | S1/S2/S4/S5 scalars |
| **v3 confirmation** | `confirm3` 0–299 | 300 | Stage 14, 16, 17 frozen run. Checked against calib/edtrain/test/confirm2/jacdiag for duplicates |
| binding calibration | `bcalib` 0–99 | 100 | template, N, mediator site, patch scope selection (Stage 18) |
| binding editor-train / val | `btrain` 0–191 / 192–239 | 240 | binding editors / λ |
| **binding confirmation** | `bconfirm3` 0–299 | 300 | Stage 18 frozen run |
| Ouro-2.6B | `edtrain` 0–239, `o26test` 0–149 | — | Stage 19 (exploratory) |

Domains: weekday and month (main), symbol (arbitrary-mapping control). Integer is not used in v3.
The edit is always the codebook query token, from query c to its counterfactual succ(c), in the same world (v1/v2 item definition).
Items whose source/counterfactual prompts differ in length or query position are excluded (v2 rule).

## 3. Stages

### Stage 14 — cosine-matched random controls (P0, most important)

Per item, pair (i → j), site s:
* d_i = h_i(x_cf) − h_i(x) and d_j = h_j(x_cf) − h_j(x);
* u = d_j / ‖d_j‖, c = cos(d_i, d_j);
* every condition replaces h_j by h_j + δ at the query token of loop j.

All constructions are done in FP64; the BF16 deviation after injection is measured.

| code | δ | ‖δ‖ | cos(δ, u) | category |
|---|---|---|---|---|
| A | d_j (target patch, = v2 C5) | ‖d_j‖ | 1 | oracle |
| B | d_i (= C4) | ‖d_i‖ | c | oracle |
| **C** | ‖d_j‖ d_i/‖d_i‖ (= C7) | ‖d_j‖ | c | oracle |
| D | ‖d_j‖ r/‖r‖, r ~ N(0, I) (4 directions) | ‖d_j‖ | ≈ 0 | control |
| **E** | ‖d_j‖ (c u + √(1−c²) v), v = unit(r − ⟨r,u⟩u), r ~ N(0, I) (8 directions; 32 on the core subset) | ‖d_j‖ | c | oracle-matched control |
| F | wrong-class source delta h_i(c″) − h_i(c), norm-matched to ‖d_j‖ | ‖d_j‖ | own | control |
| F_cm | wrong-class delta, orthogonal part kept, projection set to c | ‖d_j‖ | c | control |
| G | ‖d_j‖ c u (projection only) | c‖d_j‖ | 1 | oracle |
| H | parallel − perpendicular part of C | ‖d_j‖ | c | oracle |
| I | other-world same-class source delta, norm-matched | ‖d_j‖ | own | control |
| I_cm | other-world delta, orthogonal part kept, projection set to c | ‖d_j‖ | c | control |
| **J** | as E but r ~ N(0, Σ_i), where Σ_i is the centred covariance of training semantic deltas at source loop i, same site (8 directions) | ‖d_j‖ | c | control |
| **K** | as E but r uniform in the top-k PCA subspace of training semantic deltas at loop i (uncentred; k = smallest explaining 90% of the second moment, capped at 64; **INCONCLUSIVE if k < 4**) (8 directions) | ‖d_j‖ | c | control |

Further rules:
* C, E, F_cm, H, I_cm, J and K share norm ‖d_j‖, cosine c and projection c‖d_j‖ by construction.
* Checks are recorded for every run:
  * norm error, cosine error, orthogonality error |⟨v,u⟩|;
  * the effective BF16 delta (bf16(h_j + δ) − h_j) norm/cosine error;
  * zero-norm exclusions (‖d_i‖ or ‖d_j‖ < 1e-6);
  * identical site and position across conditions (asserted).
* All conditions that use d_j are **oracle diagnostics**, never deployable methods.
* Pairs: L1→L3, L3→L1, L2→L3. Sites: post-norm (primary) and relative layer 12 (secondary). Domains: weekday, month, symbol.
* Seeds: one `numpy.random.SeedSequence` per (namespace, domain, site, pair, condition) from base seed 20261219.
  Random directions are indexed by k = 0…K−1 and are independent of outcomes.
* Primary contrasts: C−E, C−J, C−K, C−G, C−H.
* Metrics:
  * unconditional causal success (primary);
  * eligible-only success;
  * Δ margin (target − source code logit);
  * Δ target probability;
  * success by cosine bin and by ‖d_i‖/‖d_j‖ bin.
* Statistics: random directions are first averaged within item, then items within world. Paired world-cluster bootstrap,
  2000 resamples, seed 3101, stratified by domain when pooling.
* Outputs: `cosine_matched_controls.csv`, `cosine_matched_per_world.parquet`, `cosine_matched_paired_ci.csv`,
  `cosine_matched_controls.pdf/png`.

### Stage 15 — norm–angle response surface (P0)

δ(α, c) = α ‖d_j‖ (c u + √(1−c²) v), with ‖v‖ = 1 and v ⟂ u.
* Grid: α ∈ {0.25, 0.5, 0.75, 1, 1.25, 1.5, 2} × c ∈ {0, 0.1, …, 1.0}. At c = 1 all direction types coincide and are run once.
* Direction types:
  1. isotropic v (4 directions per item, per target loop);
  2. covariance-matched v from Σ_i (4 per item, per pair);
  3. semantic v_sem = unit(d_i − ⟨d_i,u⟩u) (1 per item, per pair; skipped if ‖d_i⊥‖/‖d_i‖ < 0.05).
* The same random directions are reused across all (α, c) of an item.
* Worlds `test` 0–31 (32 per domain); 3 domains; post-norm; pairs L1→L3, L3→L1, L2→L3. Extend to 64 worlds only if the
  smoke-test throughput leaves room after P0/P1 confirmation.
* Real operations are projected into the same coordinates (α = ‖δ‖/‖d_j‖, c = cos(δ, d_j); a∥ = αc, a⊥ = α√(1−c²)),
  with point clouds and quantiles stored, using the Stage 14/16 exploration runs on `test` 0–59:
  native, direct, predicted transplant (C3), source oracle (C4), norm-matched source oracle (C7), validation-scaled transplant (C12p).
* Explanatory models: logistic regression on natural-spline features, fitted per domain × target loop.
  * M0 α;
  * M1 c;
  * M2 a∥ = α·c;
  * M3 α + c + α:c;
  * M4 a∥ + a⊥;
  * M5 M4 + semantic-direction indicator.

  Evaluation is 8-fold GroupKFold by world (all directions and conditions of a world stay in one fold). Metrics: held-out NLL, Brier, AUROC
  and ECE (10 bins). Residual performance gap: M4 fitted on **isotropic-random** grid points predicts real operations; we report
  actual − predicted success per operation with a world bootstrap.
* Outputs: `norm_angle_surface.csv/.pdf`, `norm_angle_projection_models.csv`, `semantic_vs_random_surface.pdf`.

### Stage 16 — unlabeled magnitude calibration (P0)

Edit h_j ← h_j + α_ij δ_i(h_i), where δ_i is the source loop's own v1 in-format editor (rank N−1) applied to the source
state, i.e. v2 C3.

| code | α_ij | information used | category |
|---|---|---|---|
| S0 | 1 | — | zero target labels |
| S1 | RMS_Wiki(h_j) / RMS_Wiki(h_i) | WikiText align-train, site s | zero target labels (task-independent unlabeled) |
| S2 | centred RMS ratio on WikiText | idem | zero target labels |
| S3 | ‖h_j(x)‖ / ‖h_i(x)‖ (this input) | current forward only | zero target labels |
| S4 | ‖h_j(x) − μ_j‖ / ‖h_i(x) − μ_i‖, μ = WikiText mean | current forward + WikiText | zero target labels |
| S5 | median over WikiText tokens of ‖h_j‖/‖h_i‖ | WikiText | zero target labels |
| S5t | median over **in-task unlabeled** edtrain query states of ‖h_j‖/‖h_i‖ | in-task states, no labels | target unlabeled calibration |
| S6 | median over in-task unlabeled states of ‖δ_j(h_j)‖ / ‖δ_i(h_i)‖ | **target editor** + unlabeled states | target-editor dependent |
| S7 | v2 validation scalar (= C12p) | validation counterfactual labels | supervised validation |
| S8 | ‖d_j‖ / ‖δ_i(h_i)‖ per example | target counterfactual | oracle |
| S1κ…S5κ | S × κ_i, where κ_i = cross-fitted norm-ratio de-shrinkage of the **source** editor | source training labels (already used to fit δ_i) | zero target labels |

Native calibration, using the same validation budget as C12p:
* N0: native C1.
* N1: native × v2 validation scalar (the diagonal of C12p).
* N2: native × κ_j, the cross-fitted norm-ratio de-shrinkage (N2ls: × the cross-fitted least-squares slope).

κ is computed as follows:
* split the editor-train worlds 0–191 into 5 world folds;
* refit the RRR editor at its v1 λ and rank on 4 folds and predict the held-out fold;
* κ (primary, **amended before any forward pass**) = median out-of-fold norm ratio ‖d‖/‖δ̂‖;
* κ_ls = Σ⟨δ̂, d⟩ / Σ‖δ̂‖², pooled out-of-fold, is also run as N2ls.

Amendment note: the first CPU prep pass on training folds gave κ_ls ≈ 1.00 at every site. So there is no least-squares
shrinkage along the prediction, and a slope correction would be a no-op. The norm deficit of ridge-RRR predictions
(v2: 0.79–0.95) is captured by the norm ratio instead. Both are run; κ-variants of the transfer scalars use κ (norm ratio).
No test or confirmation data had been touched.

Also kept: C2 (direct), C6 (C3 norm-matched to native).

Pairs: deployable i < j — **L1→L3, L1→L2, L2→L3 (primary)**. The offline i > j pairs (L3→L1, L2→L1, L3→L2) get
S0, S1, S2, S3, S7 and S8 only and are reported separately. Domains weekday/month/symbol; sites post-norm and L12.

**Primary unlabeled method.** Chosen once, on the validation worlds, among {S1, S2, S3, S4, S5} ∪ {S1κ…S5κ}: the highest
mean success over primary pairs × 3 domains × 2 sites (ties within 0.5 pp → fewer information sources → S-number order).
It is frozen in `configs/pilot_v3_confirm.json`; all other scalars are pre-specified auxiliaries. No per-pair choice on confirmation.

Key contrasts:
* S★ vs N0, N1, N2;
* C12p (S7) vs N1;
* each S vs C12p.

"C12p > N0" is never read as "transfer beats native".

Outputs: `unlabeled_scaling.csv`, `unlabeled_scaling_paired_ci.csv`, `scaling_comparison.pdf/png`, `native_calibration_audit.md`.

### Stage 17 — shared editor confirmation (P1)

First, an audit of v2 Stage 13: training pairs per method, world coverage per loop, unique labelled worlds, rank, parameters,
normalisation statistics, λ choice and validation pairs.

Methods. All are rank r = N−1 unless stated; λ is chosen on validation 192–239 by reconstruction MSE on the loops the editor is trained on.
| code | definition | label budget |
|---|---|---|
| M1 | loop-specific, each loop on its 64-world share (k mod 3) | 192 worlds, 192·C pairs |
| M1full | loop-specific on all 192 worlds (v1 editors) | 3×192·C pairs |
| M2 | shared over loops 1–3 (64-world shares pooled) | 192·C |
| M2full | shared on all 192 worlds × 3 loops | 3×192·C (equal unique worlds and states to M1full) |
| M3 | shared over loops 2–3 only (= leave-loop-1-out) | 192·C |
| M4 | loop-1 editor + shared 2–3 | 192·C |
| M5 | shared + per-loop centring/RMS (unlabeled) | 192·C |
| M6 | shared, rank 2r | 192·C |
| M7 | loop-specific, rank 2r (64-world shares) | 192·C |
| M8 | shared, rank 3r (= total parameters of M1) | 192·C |
| M9 | average of the three M1 affine operators (full W = LR and bias averaged, not U/V) | 192·C |
| M9full | average of the M1full operators | 3×192·C |
| M10 | shared bases + per-loop k×k cores, W_t ≈ V_in D_t U_outᵀ, closed form from M1 operators, k = r | 192·C |
| LOLO-12→3, LOLO-13→2, LOLO-23→1 (= M3) | shared on two loops (k mod 2 shares), evaluated on the held-out loop | 192·C |

Held-out-loop baselines:
* the training loops' own M1 editors applied directly;
* M9-style averages of the two training-loop operators;
* M1/M2 at that loop as in-distribution references.

Fairness is reported separately for four comparisons, without claiming all of them hold at once:
* equal rank (M1 vs M2);
* equal total parameters (M1 vs M8);
* equal training-state count (M1 vs M2, M1full vs M2full);
* equal unique labelled worlds (M1full vs M2full).

Sites: post-norm and L12. Domains: weekday/month/symbol. Loops 1–3.

Geometry (CPU, M1full and M1 operators):
* principal angles between input subspaces col(L_t) and output subspaces row(R_t);
* Frobenius cosine of W_s and W_t;
* shared rank-k approximation residual;
* joint effective rank of [W_1 W_2 W_3];
* principal angles between per-loop training semantic-delta PCA subspaces.

Outputs: `shared_editor_confirm.csv`, `shared_editor_leave_one_loop_out.csv`, `shared_editor_capacity.csv`,
`shared_operator_geometry.pdf/png`.

### Stage 18 — context-dependent entity binding (P1)

**Task.** N entities, each bound to one of N attributes; all N attributes occur in every world.

Pre-registered templates:
* B1 (colour of a carried key): "{E1} carries the {a1} key. {E2} carries the {a2} key. …\nThe selected person is {Q}.\nThe colour of their key is"
* B2 (pet): "{E1} owns a {a1}. {E2} owns a {a2}. …\nThe selected person is {Q}.\nTheir pet is a"

Names and attributes are single tokens. The answer is scored as the argmax over the N attribute tokens.

The counterfactual x_cf:
* moves Q's attribute a to succ(a) (fixed cyclic order) by swapping a with the entity that holds succ(a);
* so the token multiset, length, positions, query entity token and suffix are identical, and only two binding tokens differ.

Every entity is the selected Q once per world (N items per world).

Balancing:
* answers are balanced by the random assignment;
* entity and sentence order are random;
* the name pool and its tokenisation are recorded.

**Calibration** (`bcalib`):
1. Clean accuracy of x and x_cf for N ∈ {2, 3, 4} and both templates. Choose the largest N with clean and counterfactual accuracy ≥ 0.85, and, at that N, the template with the higher accuracy. This is a capability rule, not a transfer rule.
2. Linear decoding of the answer from the query-entity token and from each fixed suffix token (loops 1–4).
3. True-counterfactual patches at each loop's post-norm, reported separately by scope:
   (a) single position: query entity, each suffix token, final token;
   (b) query + suffix multi-position, one loop;
   (c) the same position patched persistently at loop j and every later loop;
   (d) full post-binding prefix (ceiling only; never called a local write).

**Mediator rule (frozen before confirmation).** A single position at a single loop is valid when patch success is ≥ 80% (eligible items).
* The primary mediator is the single position valid at the most loops among 1–3 (ties: higher min success).
* Transfer pairs are the ordered pairs among its valid loops.
* If no single position is valid at ≥ 2 loops, the best multi-position scope (b) valid at ≥ 2 loops is used, labelled **non-local**.
* If none: **INCONCLUSIVE**. The task is not simplified further after seeing patch results.

**Transfer conditions** at the frozen mediator, on `bconfirm3`:
* native, direct, predicted transplant (C3), source oracle (C4), norm-matched source oracle (C7);
* target patch (C5), cosine-matched isotropic random (E, 8 directions), wrong-attribute delta (succ(succ(a)), norm-matched; N ≥ 3).

Editors are ridge-RRR (rank N−1) fitted on `btrain`.

Outputs: `binding_task_audit.md`, `binding_task_results.csv`, `binding_transfer.pdf/png`.

### Stage 19 — cross-model evidence (P2)

* **Ouro-2.6B** (`ByteDance/Ouro-2.6B@1ed0425`, 5.3 GB):
  * Hook correctness: identity patch = clean logits; capture-and-replace round trip; every hook fires once per loop.
  * T2 codebook, weekday and month. Editors fitted on edtrain 0–191 (λ on 192–239). Test on `o26test` 0–149.
  * Post-norm; pairs L1→L3, L3→L1, L2→L3.
  * Conditions: C1, C2, C3, C4, C5, C7, E (8 directions), S★ (the frozen primary scalar).
  * Skipped (NOT RUN) if hook checks fail or the remaining budget is < 0.6 GPU-h.
* **Qwen2.5-1.5B**: reuse the v2 Stage 12 valid causal sites (quarter end/mid q1, q2 targets). Add E (8 directions) and report
  C7 − E with the C5 ceiling; also (C7 − E)/C5. Reference only: model families differ in size, data and training, so
  this cannot establish a causal role for weight sharing.

### Stage 18 amendment (written after the calibration screen, before any binding editor or transfer run)

Calibration result:
* B2 (pet) with N = 4 was chosen by the capability rule (clean / counterfactual accuracy 1.00 / 1.00; B1 0.995 / 0.995).
* Every query-entity, suffix, final, query+suffix, and persistent patch at loops 1–3 gave 0% success.
* Only the full post-binding span (d) succeeded (100%).

**Under the pre-registered rule, Stage 18 is INCONCLUSIVE for query/suffix mediators.** This status stands.

Added mechanism diagnostic (binding region, loops 1–3, post-norm). Q-attr is the attribute token in Q's binding sentence, H-attr the
one in the swapped holder's sentence, "+1" the next token (the identical token "." in x and x_cf):
* lexical single: Q-attr, H-attr; lexical pair: {Q-attr, H-attr};
* non-lexical single: Q-attr+1, H-attr+1; non-lexical pair: {Q-attr+1, H-attr+1};
* non-lexical span: post-binding span minus the two attribute tokens;
* persistent Q-attr+1 (loops j..3).

Amended mediator rule:
* Only **non-lexical** positions (token id identical in x and x_cf) are eligible.
* A single non-lexical position valid (≥ 80% eligible) at ≥ 2 loops → exploratory "binding-site" mediator.
* Else a non-lexical multi-position scope valid at ≥ 2 loops → labelled non-local.
* Else the stage stays INCONCLUSIVE.

Attribute-token (lexical) results are reported but never used as the mediator. Any transfer result at such a mediator is
labelled post-hoc-exploratory (selected after the first screen failed) and is then checked on `bconfirm3` with the frozen config.

Second screen result (before any binding editor or transfer run):
* Q-attr alone flips the answer at loops 1, 2, 3 (99.8 / 98.3 / 98.5% eligible).
* H-attr alone does nothing (≤ 0.8%).
* Every non-lexical position or scope gives 0.0% at every loop: Q-attr+1, H-attr+1, their pair, span minus attributes, persistent Q-attr+1.

**Stage 18 is therefore INCONCLUSIVE for non-lexical mediators (final).** The binding is carried by the lexical
state of the attribute token in Q's sentence, which later loops retrieve by attention.

As a labelled *lexical* replication in a second task (attribute token whose role is set by the binding context; query
tokens identical), the Stage 18 transfer conditions are run at Q-attr:
* pairs L1→L3, L3→L1, L2→L3;
* exploratory on `bcalib`, then frozen on `bconfirm3`.

This result is never used for Case F, and it is reported under Case G (claims restricted to lexical token states).

## 4. Freeze and confirmation

Before any confirmation job is submitted, `configs/pilot_v3_confirm.json` is written (with a content sha256), the
`confirm3` / `bconfirm3` manifests are written, and both are committed. The freeze covers:
* domains, sites, pairs, conditions, random-direction counts and seeds;
* primary contrasts, the primary unlabeled scalar, κ values, editor hyper-parameters;
* the binding template, N, mediator and scope;
* evaluation and exclusion rules.

Confirmation jobs read only that file. Exploration and confirmation results are reported separately.

## 5. Decision rules (recorded now; several may hold at once)

Primary aggregate for Stage 14: confirmation, post-norm, weekday + month, pooled over the 3 pairs, unconditional success.

| case | rule (confirmation) |
|---|---|
| A | C − E ≥ 10 pp and 95% CI lower bound > 0 |
| B | A holds, and C − J and C − K both have CI lower bound > 0 |
| C | C − E 95% CI inside [−5, +5] pp, **and** Stage 15 M4 fitted on isotropic random explains C7 within ±5 pp (residual-gap CI inside ±5) |
| D | N1 − S★ (primary pairs × 3 domains × 2 sites, pooled) has 95% CI upper bound ≤ 3 pp |
| E | M2 − M1 (loops 1–3 × 3 domains × 2 sites, pooled) has 95% CI lower bound ≥ −1 pp and params(M2) ≤ ½ params(M1) |
| F | binding mediator valid on confirmation (C5 ≥ 80%) **and** C7 ≥ 0.9 × C5 **and** C − E falls in the same class (A / C / between) as the codebook |
| G | binding mediator valid but C7 < 0.9 × C5, or the C − E class differs → narrow claims to lexical tokens |

If the binding mediator is invalid, neither F nor G is declared (INCONCLUSIVE).
"Between" = C − E significant but < 10 pp, or not significant but CI not inside ±5.

## 6. Statistics

* World is the unit. Random directions are averaged within item, then items within world.
* Paired bootstrap over worlds: 2000 resamples, seed 3101, stratified by domain.
* Reported for every result: point, paired difference, 95% CI, world count, eligible coverage, and absolute and relative effects (Δ/reference).
* Loops, positions, directions and pairs are never treated as independent samples.
* No multiple-comparison correction. Only the pre-registered primary aggregates support case decisions; everything else is descriptive.

## 7. Budget (5 B300 GPU-h, single-GPU sbatch jobs)

| block | estimate (GPU-h) |
|---|---|
| smoke + throughput | 0.05 |
| exploration Stage 14/16/17 (`test` 0–59, 2 sites) + validation (Stage 16) | 0.45 |
| Stage 15 grid | 0.55 |
| confirmation Stage 14/16/17 (`confirm3`, 300 worlds × 3 domains × 2 sites) | 1.5 |
| Stage 18 binding (calibration, extraction, confirmation) | 0.4 |
| Stage 19 (Ouro-2.6B download/check/run; Qwen controls) | 0.4 |
| reserve | 0.9 |

* Order of cuts if short: Stage 19 → Stage 15 extension → Stage 17 secondary methods → L12 in Stage 14.
* Logged per job: sacct records, peak memory, seeds and disk.
* New disk target ≤ 30 GB. Per-run parquet files stay out of git (sha256 manifest); per-world aggregates are committed.
* No backbone training, no weight changes, no paid APIs, no foreground `srun`.

### Amendment (e) — state at the freeze (exploration only; written before any confirmation job)

Exploration (`test` 0–59; Stage 15 `test` 0–31; Stage 18 `bcalib` 0–99) gave, on the pre-registered primary aggregates:
C − E = +37.4 pp [36.2, 38.6] (Case A/B pattern; C − J +52.2, C − K +46.5); N1 − S3 = +0.94 pp [0.57, 1.31]
(Case D pattern); M2 − M1 = −0.11 pp [−0.37, +0.15] (Case E pattern). Stage 15: the semantic orthogonal component
beats isotropic random at equal (α, c) by +22 to +40 pp (c < 1). These are exploratory and do not change any
confirmation parameter: the confirmation set (`confirm3` 0–299, `bconfirm3` 0–299) is run once with
`configs/pilot_v3_confirm.json` as frozen in the same commit as this paragraph. Analysis-only fixes made after
exploration (no effect on what is run): a key collision in `paired()` output columns, de-duplicated contrast lists,
and the Monte-Carlo stability table now skips domains without the 32-direction subset (symbol, by design).
