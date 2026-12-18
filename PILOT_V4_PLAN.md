# LoopLens — Pilot v4 Plan

Branch `cc/pilot-v4` (from Pilot v3 result commit `71599cc`; v3 freeze commit `bb84a98`). Written 2026-12-18 **before any
v4 forward pass**. v1–v3 code, results, reports and caches are not modified; v4 writes only to `results/pilot_v4/`,
`cache/pilot_v4/`, `figures/v4/`, `logs/v4/`. Models: `ByteDance/Ouro-1.4B@574fa66` (main) and `ByteDance/Ouro-2.6B@1ed0425`
(Stage 24), BF16, 4 loops, `exit_at_step=3`, `use_cache=False`. No backbone training, fine-tuning or weight change.

Pre-plan checks (CPU only, done before this file):
* v3 freeze: `configs/pilot_v3_confirm.json` verifies (content hash `6ddf91d4…`, 14 artifacts + 12 code files unchanged);
  every v3 confirmation run recorded that hash; cache deviation 0.0.
* The v3 numbers quoted in the v4 brief reproduce exactly from `results/pilot_v3/stage14/confirm/cosine_matched_per_world.parquet`
  (post, weekday + month: C 99.38, E 61.40, F_cm 8.21, G 66.38, H 12.47, I_cm 96.29, J 46.59, K 52.07).
* Geometry preview on v3 data (`confirm3` 0–63, no forward pass): median ‖h+C‖/‖h‖ and ‖h+E‖/‖h‖ agree to ≤ 0.007 in all
  six (domain × pair) cells; cos(h, t) ≈ −0.13 to −0.23. The radial mismatch of E is therefore small **in median**; Stage 20
  tests whether it matters per item.

## 0. Questions and what may falsify v3

v3 found C (norm-matched real source delta) − E (isotropic random matched in ‖δ‖ and cos(δ, t)) = +38.0 pp on the
confirmation set. v3 did **not** match ⟨δ, h⟩, so the edited-state norm ‖h+δ‖ and the distance to the counterfactual state
may differ between C and E. v4 treats every v3 claim as open; a new control may fully explain the v3 gap.

| RQ | question | stage |
|---|---|---|
| RQ1 | does the advantage survive matching the radial relation between edit and current state? | 20 |
| RQ2 | does the orthogonal component encode source erasure, target writing, or a specific transition? | 21 |
| RQ3 | can updates be composed across independent contexts into held-out transitions? | 22 |
| RQ4 | does a readout-relevant subspace explain the effect? | 23 |
| RQ5 | does the primary effect hold on an independent Ouro-2.6B confirmation set? | 24 |
| — | optional non-lexical mediator screen | 25 |

## 1. Data, sets and isolation

| set | namespace / range | use |
|---|---|---|
| training / donor pool | `edtrain` 0–191 (1.4B: `cache/stage4/edtrain_*_states.npy`, all sites; 2.6B: `cache/pilot_v3/stage19/o26_edtrain_*.npz`, post) | covariances / subspaces (R2, R3), donor deltas (Stage 21), training edges and prototypes (Stage 22), empirical subspaces (Stage 23) |
| validation | `edtrain` 192–239 | 2.6B native α (N1) only |
| exploration 1.4B | `confirm3` 0–63 (v3 confirmation worlds, already analysed in v3) | method debugging, design, cost; never confirmatory |
| exploration 2.6B | `o26test` 0–63 (v3 Stage 19 worlds) | idem |
| **confirmation** | `confirm4` 0–299 per domain | all confirmatory results, both models |

`confirm4` is checked against calib 0–99, edtrain 0–239, test 0–299, confirm2 0–299, confirm3 0–299, jacdiag 0–95 and
o26test 0–149 (exact duplicates, same mapping, within-set duplicates) in `manifests/pilot_v4_confirm_manifest.json`.
Domains: weekday, month (primary); symbol (auxiliary, Stage 20 only). Site: post-iteration norm (primary); relative layer 12
(secondary, Stage 20 only). Pairs: L1→L3, L3→L1, L2→L3. Query token of the T2 codebook template (as v1–v3).

## 2. Stage 20 — radial-matched controls (P0)

Per item and pair (i → j), FP64:
* h = clean target-loop state at the site; t = h(x_cf) − h (target delta); s = C = ‖t‖·d_i/‖d_i‖ (v3 C).
* Q = orthonormal basis of S = span(h, t) (Householder QR, rank checked); p = QQᵀs; r = s − p.

| code | δ | matched to C |
|---|---|---|
| A | t | ceiling (oracle) |
| C | s | — |
| E, H, J, K | v3 definitions (cos(δ,t) and ‖δ‖ matched) | as v3 |
| **R1** | p + ‖r‖·v, v = unit((I − QQᵀ)z), z ~ N(0, I) (two projection passes) | ‖δ‖, cos(δ,t), ⟨δ,h⟩, cos(δ,h), ‖h+δ‖, ‖h+δ−(h+t)‖ |
| **R2** | as R1 with z ~ N(0, Σ_i) (centred covariance of training succ-deltas, source loop, same site; v3 J) | idem |
| **R3** | as R1 with v uniform in U ∩ S⊥, U = v3 K subspace (source loop PCA, 90% energy, ≤ 64). Basis: B = U·null(QᵀU) (SVD, tol 1e-10). Numerical rank k_∩ recorded; **INCONCLUSIVE if k_∩ < 4**. v is drawn inside B, never projected afterwards | idem, and v ∈ U |
| **R4** | p − r (reflection of the residual) | idem |
| **R5** | p (projection onto span(h, t) only) | ⟨δ,h⟩, ⟨δ,t⟩ only |
| **R6** | E's edited state rescaled: δ = (h+E_k)·‖h+C‖/‖h+E_k‖ − h (paired with E direction k) | ‖h+δ‖ only; changes ‖δ‖ and angles → auxiliary diagnostic |

Random directions: E, J, K, R1, R2, R3, R6 use 8 directions per item; on the exploration core subset (post, weekday + month,
L1→L3) E and R1 use 32 to check Monte-Carlo convergence. Seeds: `seed_for(namespace, domain, site, i, j, condition)` (v3
scheme, base 20261219), directions indexed by k.

Recorded per run (FP64 unless stated): ‖h‖; ‖h+δ‖ (intended and actual BF16-injected); ‖δ‖; radial component ⟨δ, ĥ⟩;
cos(δ, t); residual ‖δ − QQᵀδ‖; rank of the constrained space; FP32 and BF16 matching errors relative to C; causal success,
retention, unrelated output, margin change. **RMSNorm check:** the edited state is read downstream through the next layer's
`input_layernorm` (post site: layer 1 of loop j+1; L12: layer 13), n(x) = w ⊙ x/rms(x). We record cos(n(h+δ), n(h+t)) and
‖n(h+δ) − n(h)‖, and compare C with R1–R4 (the weight w is elementwise, so raw-space matching need not carry over exactly).

Condition sets (confirmation): post weekday/month — A, C, E, H, J, K, R1–R6; L12 weekday/month — the same set unless the
smoke-test cost forces a cut (decided at the freeze from cost only, in this order: R6, J, K at L12); symbol post — A, C, E, H,
R1, R4, R5.

Primary contrasts: **C − R1** (decision), C − R2, C − R3, C − R4, R1 − E. Secondary: C − E, C − R5, C − R6, C − H, C − J, C − K.
If C − R1 is clearly smaller than C − E we report (R1 − E)/(C − E) as "share of the v3 gap closed by radial matching" — a
descriptive ratio, not a mediation proportion.

## 3. Stage 21 — erase vs write vs transition (P0)

Recipient: every query class A of each world (all N items). Target B by a balanced schedule, type τ = (index(A) + k) mod 3:
* τ = 0: successor B = succ(A) (the v1–v3 transition);
* τ = 1: fixed random derangement π per domain (seed `v4-perm-<domain>`), π(A) ∉ {A, succ(A), pred(A)};
* τ = 2: random non-adjacent B (cyclic distance ≥ 2, B ≠ π(A)), seeded per (world, A).

Donor classes per item: C uniform ∉ {A, B}; D uniform ∉ {A, B, C}. One donor world per (recipient world, A, pair), uniform
from `edtrain` 0–191 (independent of every recipient). Donor deltas are real source-loop (loop i) deltas in the donor world:

| donor | transition | same_source | same_target |
|---|---|---|---|
| D1 | A→B | 1 | 1 |
| D2 | A→C | 1 | 0 |
| D3 | C→B | 0 | 1 |
| D4 | C→D | 0 | 0 |
| D5 | B→A (reversed) | — | — |
| D6 | random (G1: isotropic, 2 directions; G2: = E, 4; G3: = R1, 4) | — | — |
| D7 | A→B in the recipient world (= C) | — | — |

Groups (applied to D1–D6; every donor uses the **same** recipient quantities in a given item):
* G1: δ = ‖t‖·unit(d_donor) (norm only);
* G2: δ = c_C‖t‖u + √(1−c_C²)‖t‖·unit((I − uuᵀ)d_donor), c_C = cos(s, t) (v3 C projection; v3 "cm" construction);
* G3: δ = p_C + ‖r_C‖·unit((I − QQᵀ)d_donor) (Stage 20 double matching).

Outcomes from the world's code-table logits L (clean L⁰), centred logits ℓ = L − mean(L):
target success (argmax = code B), source retention (code A), donor-target hit (code of the donor's target: C for D2, D for D4,
A for D5), unrelated output, Δℓ_B, Δℓ_A (suppression = −Δℓ_A), Δℓ_donor-target, Δ(L_B − L_A).

Factorial on D1–D4 per group: y = β0 + β_s·same_source + β_t·same_target + β_st·same_source·same_target, i.e.
β_s = D2 − D4, β_t = D3 − D4, β_st = D1 − D2 − D3 + D4, on world means, world-cluster bootstrap. Raw cell means are always
reported. Primary group **G3**; G2 must agree in sign for a robust statement.

Pairs: L1→L3, L3→L1, L2→L3; post; weekday + month. Plus A (target patch) per item.

## 4. Stage 22 — cross-world composition and held-out edges (P1)

Directed class graph per domain. A fixed split (seed `v4-graph-<domain>`) holds out ⅓ of the unordered class pairs
(weekday 7/21, month 22/66); **both directions of a held-out pair are test edges and never training edges** (the reverse is
reported separately). Constraints: every test edge has ≥ 2 two-step and ≥ 1 three-step paths through training edges; every
class is in ≥ 2 training pairs; successor and non-successor pairs appear in both sets.

Training worlds `edtrain` 0–191 supply training-edge deltas d_w(X→Y) = h_w(Y) − h_w(X); recipients are `confirm4` worlds.
Per recipient world and query class A with ≥ 1 test edge, one test edge (A, B) (rotation). Conditions, at target loop j ∈ {3, 1}
with loop-j deltas (within-loop composition):

| code | delta | note |
|---|---|---|
| T1 | t (target oracle) | oracle |
| T2 | d_w(A→B) from one training world | **oracle reference**: uses the held-out edge |
| T3 | d_w1(A→C) + d_w2(C→B), w1 ≠ w2, C random valid intermediate | main |
| T4 | d_w1(A→C) + d_w2(C→D) + d_w3(D→B), distinct worlds | path length 3 |
| T5 | μ_B − μ_A, μ_A from even, μ_B from odd training worlds (class prototypes, no edge, no world gives both) | prototype |
| T6 | sum of two random training edges (not an A→B path), 2 instances | random edges |
| T7 | d_w1(A→C) + d_w2(C′→B), C′ ≠ C | inconsistent path |
| T8 | φ_B − φ_A, class potentials by least squares on training edges where **each training world contributes one edge** (no within-world telescoping) | graph potentials |

Each delta is run raw and norm-matched to ‖t‖ (T6 raw is scaled to ‖T3 raw‖). The identity
(h_B − h_A) = (h_C − h_A) + (h_B − h_C) never enters: no condition sums two deltas of the same world.

Cross-loop composition (pairs L1→L3, L3→L1, L2→L3): T3 from source-loop deltas scaled four ways — raw; training statistic
(median ‖d_j‖/‖d_i‖ over training edges); v3 S3 (‖h_j‖/‖h_i‖ of the recipient); oracle norm (‖t‖) — plus the cross-loop same-edge
donor (oracle reference).

Metrics: cos(δ, t), ‖δ‖/‖t‖ − 1, success, Δ margin; by path length (T3 vs T4) and by intermediate class (adjacent to A/B or not).

## 5. Stage 23 — readout-relevant subspaces (P1)

Post site, target loops j = 3, 1 (pairs L1→L3, L3→L1; L2→L3 if the cost allows, decided at the freeze), weekday + month.
* **R_local**: gradients of the N−1 margins m_k = L_k − L_A (k ≠ A over the world's code table) w.r.t. the target-loop state at
  the query token, by reverse mode through the real remaining computation (one VJP per margin, `retain_graph`; BF16 model,
  FP32 check on a subset in exploration). Orthonormalised (QR); numerical rank recorded.
* **R_path**: the same gradients at h(τ) = h + τ·t, τ ∈ {0, .25, .5, .75, 1}; rows unit-normalised, SVD, k = smallest rank with
  ≥ 99% energy. Uses the counterfactual path → **oracle mechanism diagnostic**, never a deployable method.
* **R_empirical**: uncentred PCA of training deltas of all ordered class pairs at the target loop (edtrain 0–191), 90% energy,
  cap 64. This is an empirical delta subspace, **not** a Jacobian row space.

Diagnostics: dimension; fraction of ‖s‖² and ‖t‖² inside R; cos(P_R s, P_R t); complement norms; principal angles between
R_local, R_path and R_empirical; first-order g·δ vs actual margin change.

Interventions on s = C (P_R = projector onto R, P_⊥ = I − P_R):
* F1 keep P_R s, randomise the rest at its norm; F2 keep P_⊥ s, randomise inside R at ‖P_R s‖; F3 P_R s only; F4 P_⊥ s only;
  F5 inside R match norm and cos to P_R t, outside random;
* extended (primary): R⁺ = span(R, h, t). **F1x** keeps P_{R⁺}s (hence ⟨δ,h⟩ and ⟨δ,t⟩) and randomises the rest;
  **F2x** keeps P_S s + P_{R⁺⊥}s and randomises only the part in R⁺ ⊖ S at its norm.
* Directions: F1, F2, F5 4 each; F1x, F2x 8 each. R1 and C are taken from Stage 20 (same items).

## 6. Stage 24 — Ouro-2.6B confirmation (P0)

`confirm4` 0–299, weekday + month, post, pairs L1→L3, L3→L1, L2→L3. Hook audit and loop count re-checked in the job.
Conditions: A (= C5), C (= C7), C4, E (8), H, F_cm, I_cm, R1 (8), R4, N0 (native), N1 (native × validation α: v2 grid
{0.25 … 4}, v2 rule, selected on 2.6B `edtrain` 192–239 before the freeze), C3 (source transplant), S3 (‖h_j‖/‖h_i‖ × C3).
Editors: the v3 2.6B editors (rank N−1, fit edtrain 0–191). Contrasts: C − E, C − R1, C − H, I_cm − F_cm, N1 − S3, N0 − S3.
1.4B and 2.6B are reported separately; same family → no cross-architecture claim.

## 7. Stage 25 — non-lexical mediator screen (P2, optional)

v3 already screened, on the binding task, single and persistent query-entity patches, multi-position query + suffix patches,
query-only patches that leave the binding table untouched, and persistent non-lexical patches (all 0–0.75%). Admission rule
for any new screen: clean ≥ 85%, counterfactual ≥ 85%, target oracle patch ≥ 80%, query identity fixed, no full-prefix
replacement. A new screen is run only if budget remains after P0/P1 and only with existing caches; otherwise
**NO ELIGIBLE MEDIATOR / INCONCLUSIVE** stands, which is not evidence that no non-lexical representation exists.

## 8. Statistics

World = unit. Random directions → item mean → world mean (pairs averaged within world for pooled aggregates). Paired
world-cluster bootstrap, 2000 resamples, seed 3101, stratified by domain when pooling. Reported: absolute success, paired
difference, 95% CI, number of worlds, eligible coverage, retention, donor-target rates, margin changes. Unconditional success
is primary; eligible-only is reported. Exploration and confirmation are reported separately. Nothing (scalar, rank, site,
subspace dimension) is chosen on the confirmation set. Checks: world duplicates and same mappings, template / item validity,
FP32 and BF16 matching errors, degenerate vectors (‖·‖ < 1e-6 excluded and counted), random-direction dependence
(8 vs 32), conditional-selection effects (eligible vs unconditional). Per-world and key per-item summaries are committed;
per-run parquet files stay out of git with sha256 in `results/pilot_v4/RUNS_MANIFEST.json`.

## 9. Decision criteria (fixed now; several may hold; mixed / inconclusive allowed)

Primary aggregate unless stated: confirmation, post, weekday + month, 3 pairs pooled (pairs averaged within world).

| case | rule |
|---|---|
| A | C − R1 ≥ 10 pp, CI lower > 0, and C − R1 CI lower > 0 in weekday and in month separately |
| B | C − R1 ≤ 3 pp (point) and R1 − E ≥ 10 pp with CI lower > 0 |
| C | Stage 21, G3: β_s on Δℓ_A has CI < 0 and |β_s(Δℓ_A)| ≥ 2|β_s(Δℓ_B)|; and β_t on Δℓ_B has CI > 0 and |β_t(Δℓ_B)| ≥ 2|β_t(Δℓ_A)| |
| D | Stage 21, G3: β_st on Δ(L_B − L_A) has CI lower > 0 and β_st on success ≥ 5 pp with CI lower > 0 |
| E | Stage 22, within-loop raw, j ∈ {3,1} pooled: T3 − T6 ≥ 10 pp and T3 − T7 ≥ 10 pp (CI lower > 0), and T2 − T3 CI upper ≤ 5 pp |
| F | Stage 23, for a subspace R of dim ≤ 64: F1x − R1 ≥ ½(C − R1) with CI lower > 0, and C − F2x ≥ 10 pp with CI lower > 0 (not applicable if C − R1 < 5 pp) |
| G | Stage 24: the 1.4B Stage 20 outcome class reproduces on 2.6B (Case A: C − R1 ≥ 10 pp, CI > 0, both domains; Case B: C − R1 ≤ 3 pp) and C − E CI lower > 0 |

None of these establishes a causal role of weight sharing.

## 10. Budget (4 B300 GPU-h; single-GPU sbatch; no foreground srun)

| block | estimate |
|---|---|
| smoke + cost measurement (1.4B, 2.6B, gradients) | 0.10 |
| exploration 1.4B (`confirm3` 0–63: Stages 20–23) | 0.45 |
| 2.6B prep (hook audit, `confirm4` + validation states), N1 selection, exploration | 0.15 |
| confirm Stage 20 (post + L12 weekday/month, symbol post) | 0.80 |
| confirm Stage 21 | 0.20 |
| confirm Stage 22 | 0.15 |
| confirm Stage 23 | 0.60 |
| confirm Stage 24 (2.6B) | 0.40 |
| reserve | 1.15 |

Order of cuts if short (before the freeze, from measured cost only): Stage 25 → Stage 23 L2→L3 → Stage 23 worlds 150–299 →
Stage 20 L12 secondary conditions → Stage 22 month. P0 (Stages 20, 21, 24) is never cut. New disk ≤ 30 GB.

## 11. Freeze

Before any confirmation job: `configs/pilot_v4_confirm.json` (content sha256; sha256 of every artifact read by confirmation
jobs and of the confirmation code) and the `confirm4` manifest are committed. Each confirmation job verifies both hashes at
start and refuses to run on mismatch. Execution amendments are dated and appended below.

## 12. Pre-freeze amendments (2026-12-18, after smoke + exploration; no confirmation-world intervention run yet)

* Measured cost (exploration): 1.4B Stages 20–22 weekday 64 worlds 306 s, month 686 s; Stage 23 (32 worlds, 3 pairs)
  weekday 125 s, month 311 s; 2.6B Stage 24 (64 worlds) weekday 95 s, month 211 s. GPU used before the freeze:
  0.55 GPU-h (13 jobs, 1 failed at submission with 0 s). Projected confirmation: Stages 20–22 ≈ 1.3 h, Stage 23 (3 pairs)
  ≈ 0.86 h, Stage 24 ≈ 0.38 h → total ≈ 3.1 h with only 0.9 h reserve. Following the cut order of §10, **Stage 23
  L2→L3 is dropped** (Stage 23 pairs L1→L3, L3→L1; projected ≈ 0.62 h, reserve ≈ 1.15 h). Nothing else is cut.
* Block-level FP64/FP32 matching summaries are computed on the first 512 rows of each block (CPU cost); the per-run
  geometry of the actually injected BF16 delta (all runs) is recorded on GPU and is the reported matching error.
* Stage 23 shared basis: pooled R_path rows from edtrain 0–31 (90% energy, ≤ 64) — computed inside each job on the
  training worlds only; exploration showed dims 37–52.
* Smoke checks passed: identity patch = clean; FP32 VJP vs central finite differences r = 0.9997 / 0.99996 (loops 1 / 3);
  BF16 vs FP32 margin-gradient cos median 0.998 / 0.999; 2.6B hook audit (48 layers × 4 loops) exact; 2.6B N1 α
  (edtrain 192–239): weekday L1 1.0, L3 1.25; month L1 1.0, L3 1.5.
* Exploration outcomes (confirm3 0–63 / o26test 0–63) are reported in the report as exploration only; no scalar, rank,
  subspace dimension, site or condition was changed because of them.
