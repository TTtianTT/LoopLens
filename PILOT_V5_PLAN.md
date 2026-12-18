# LoopLens — Pilot v5 Plan

Branch `cc/pilot-v5` (from Pilot v4 result commit `c6482ed`). Written 2026-12-18 **after smoke tests and exploration on
`confirm4` worlds and before any run on the v5 confirmation worlds** (`confirm5`, `confirm5dim`). v1–v4 code, results,
reports and caches are not modified; v5 writes only to `results/pilot_v5/`, `cache/pilot_v5/`, `figures/v5/`, `logs/v5/`
and to new files (`src/looplens/v5/`, `scripts/v5_*.py`, `tests/test_v5.py`). Models (BF16 unless noted, no weight change):
`ByteDance/Ouro-1.4B@574fa66` (main), `ByteDance/Ouro-2.6B@1ed0425` (Stage 32), `Qwen/Qwen2.5-1.5B@8faed76` (Stage 29, **FP32**).

## 0. Questions

v4 found that the target delta is carried by a 12–19-dim per-item *path* subspace R_path (gradients of the code margins along
h → h + t) holding 4–5 % of its energy, that a pooled 37–52-dim R_shared kept 99 % of C success with 4–7 % of the energy, and
that removing R kills the edit. v4 left open whether this needs the *counterfactual path*, whether R transfers, whether it
works without test-time counterfactuals, and whether it is looped-specific. Every v4 claim is open; a new control may
overturn it.

| RQ | question | stage |
|---|---|---|
| RQ1 | is the counterfactual path necessary (vs clean / midpoint / endpoint / random-path / wrong-class gradients)? | 26 |
| RQ2 | does a functional subspace transfer across domain, template, output-code vocabulary, loop and class? | 27 |
| RQ3 | does projection work without test-time counterfactual states or oracle norms? | 28 |
| RQ4 | does a dense Transformer show the same phenomenon (reference only)? | 29 |
| RQ5 | does projection suppress realistic interference? | 30 |
| — | intrinsic dimension vs number of classes / candidates / training worlds | 31 |
| — | Ouro-2.6B replication | 32 |

## 1. Data, sets and isolation

| set | namespace / range | use |
|---|---|---|
| basis / editor training | `edtrain` 0–149 (bases), 0–191 (editors), letters codes, T2 | all bases (Stages 26–32), Stage 30 G/H editors |
| validation | `edtrain` 192–239 | ridge λ of Stage 28 L48 / RRR48 and Stage 30 G/H editors; v1/v2 artifacts as frozen |
| template / code training | `edtrain` 0–29 rendered with T1 / T3, and with the disjoint `words` code vocabulary | Stage 27 native-template / native-code bases |
| class-subset training | `edtraindim` deduplicated worlds (manifest `dim_ks.train`) | Stage 31 |
| calibration (Qwen) | `calib` 0–99 | Stage 29 layer validity (A ≥ 0.8, eligible ≥ 0.7) |
| exploration | `confirm4` 0–47 (S26–S30), 0–31 (S31, S32): v4 confirmation worlds, already analysed in v4 | design, debugging, cost; never confirmatory |
| **confirmation** | `confirm5` 0–299 per domain (letters, T2; plus T1 / T3 renderings and `words` worlds); `confirm5dim` (manifest `dim_ks.test`) | all confirmatory numbers |

`manifests/pilot_v5_confirm_manifest.json` checks every confirmation set against calib 0–99, edtrain 0–239 (letters and
words), test / confirm2 / confirm3 / confirm4 0–299, jacdiag 0–95, o26test 0–149 and the class-subset training worlds:
0 exact duplicates, 0 within-set duplicates in all 14 sets. Class-subset worlds (2–10 classes) collide by chance, so
both their training and test lists are deduplicated (`looplens.v5.data.unique_ks`) and test excludes all training worlds.

Domains: weekday (7) and month (12) primary; symbol (12) secondary (Stage 27). **integer is excluded** by the
pre-specified validity rule (domain valid iff clean eligible rate ≥ 0.90 and oracle patch A ≥ 0.95 on eligible items for
both pairs, on exploration worlds): integer had eligible 0.834 and A = 0.914 at L3 (`explore_confirm4_s27dom_integer`).
Site: post-loop norm output `it{t}_post`, query token X of the T2 codebook prompt (as v1–v4).

## 2. Engine

All runs use the suffix-replay engine `looplens.v5.replay.SuffixEngine`: an edit at the query token cannot affect earlier
positions, so prefix K/V (per world) are cached once and only the ≈ 4 suffix tokens are recomputed; clean suffix states at
the edit site are cached so only later steps run. Verified against full forward passes (`results/pilot_v5/smoke/`):
Ouro-1.4B / 2.6B argmax agreement 1.0 for clean, target-patch, C and random edits at three sites (both the slow and the
start-state paths), max logit diff ≤ 0.31 at logit scale ≈ 11 (BF16); Qwen FP32 agreement 1.0, max logit diff 1e-4,
finite-difference gradient correlation 0.999996 (BF16 Qwen had 95–100 % agreement because of near-ties → Stage 29 uses
FP32). Margin gradients (VJP through the replay) agree with v4 `grads()` (median cos 0.998–0.999). Throughput 4–14 k runs/s
(Ouro-1.4B) vs 0.7–1.1 k for full forward passes.

## 3. Stage 26 (P0) — is the counterfactual path necessary?

Per item, pair (i → j) ∈ {L1→L3, L3→L1}: h = clean state at the target loop, t = target delta, s = C = ‖t‖·unit(d_i).
Bases at the target loop, all built on `edtrain` (never on test):

| code | rows | note |
|---|---|---|
| B0 local | margin gradients at h (per item, rank ≤ N−1) | v4 "local" |
| B1 pooled clean | gradients at clean states h | τ = 0 only |
| B2 endpoint | at h + t (= the clean target-class state) | τ = 1 |
| B3 midpoint | at h + t/2 | τ = 0.5 |
| B4 start+end | τ ∈ {0, 1} | |
| B5 interior | τ ∈ {.25, .5, .75} | |
| B6 full path | τ ∈ {0, .25, .5, .75, 1} | = v4 R_shared construction |
| B7 random path | h + τ‖t‖u, u isotropic | norm-matched |
| B7c cov. random path | u ~ N(0, Σ_Δ) (training-delta covariance), scaled to ‖t‖ | norm + covariance matched |
| B8 wrong-class path | h → wrong-class (non-successor) state of the same world | |
| B9 other-world path | h → same class in another world of the same 30-world block | |
| B10 Δ-PCA | uncentred PCA of training deltas | no gradients |
| B11 random | orthonormal random | |
| B12 activation PCA | centred PCA of training states | |
| B13 editor output | row space of the v1-style RRR map from training states to deltas | |

Each pooled basis = SVD of **pooled, unit-normalised raw gradient rows** (exactly the v4 `shared_basis` construction; it is
*not* a per-sample PCA followed by aggregation). Two configurations: **W** = same 30 training worlds for every family;
**G** = same gradient budget (150 path points per item set: τ-families use 150/P worlds, e.g. B1 150 worlds × 1 point, B6
30 worlds × 5 points = 1 800 gradient states in month, 1 050 in weekday). Five-point families have G ≡ W. Ranks
4 8 12 16 24 32 **48** 64 96 128 and the v4 free rank (min(64, k_e90)); a rank is skipped if it exceeds the numerical rank.
Interventions (global basis U, S = span(h, t), R′ = span(R, h, t) ⊖ S): F3 = P_R x, F4 = x − P_R x, F6 = ‖x‖·unit(P_R x)
(energy-matched), F1 / F2 / F1x / F2x as v4; inputs x = s (primary) and t. References A (target patch), C (= s), R1 (v4
radial double-matched random). Reported per basis: nominal / effective rank, gradient count, worlds, unique states,
gradient seconds, CPU seconds, memory, spectrum (k_e50…k_e99, energy at each rank), retained energy of s and t.

**Primary (H26-D, decision A):** Exp D (same rank 48, same gradient budget), F3(s): **B6|G − B1|G**, weekday + month pooled
(domain-stratified world bootstrap, pairs averaged within world), and in each domain.
**Key secondary (decision B / mechanism), equivalence margin ±3 pp (95 % CI inside [−3, +3]):** B6 − B3 (midpoint),
B6 − B5 (interior), B6|W − B7c|W (random covariance path), B6|W − B8|W (wrong-class path); difference tests B6|W − B7|W,
B6|W − B9|W, B6|G − B2|G, B6|G − B4|G. Exp A (same worlds) = all W contrasts; Exp B / C = G and rank-fixed tables.

## 4. Stage 27 (P0) — transfer

Bases per training condition (edtrain, target loop j ∈ {1, 3}, rank 48): B6nat[d] (30 worlds, natural row count),
B6rows[d] (equal gradient rows = 6 300), B6states[d] (equal path states = 1 050), B1nat[d], B10[d], B11, **mixed**
(equal rows from weekday + month + symbol), **lodo[d]** (mixture of the other two), T1 / T3 / words B6nat (weekday, month),
loco[d, c] (B6nat without any path from or to class c and without c's code margin — a *weak* class holdout: c and its code
still appear in every training prompt's codebook rows). No basis is refit on the test domain.
Test: confirm5 weekday / month / symbol (T2, letters); weekday / month rendered with T1 and T3; weekday / month with the
`words` code vocabulary (clean accuracy reported first). Pairs L1→L3, L3→L1. Interventions on s: F3 F4 F6 F1x F2x
(rank 48; F3 also at free / 16 / 96 for B6nat), F3 on t (oracle), **N5** = P_R(N4) with N4 = S3-scaled frozen v1 editor of
the test domain (non-oracle input, reported separately from s / t). Cross-loop: the loop-(4−j) B6nat applied at loop j.

**Primary (H27, decision C):** cross-domain loss = native (test-domain B6nat) − transferred (other-domain B6nat), F3(s), rank
48, paired by world, macro over the 6 ordered (train ≠ test) pairs of {weekday, month, symbol}; also per test domain,
worst domain, LODO loss, mixed loss. C holds iff macro loss CI upper ≤ 5 pp **and** cross-template (T1, T3) and cross-code
(words) losses each have CI upper ≤ 5 pp. Geometry: principal angles, mean cos², Grassmann distance, effective shared dim,
#cos > 0.9 between all rank-48 bases.

## 5. Stage 28 (P0) — non-oracle editing

Frozen v1 editors (ridge-RRR rank N−1 per loop), v2 scalar α, v3 M2 shared editor; bases B6 / B1 / B10 / B11 from edtrain
0–149 at loops 1–3, rank 48. Test-time inputs: clean h_i, h_j only. **The basis is trained with semantic counterfactual
supervision; the method is supervised at training time and label-free at test time, not unsupervised.**
N0 E_j(h_j) · N1 α·N0 · N2 E_i(h_j) · N3 E_i(h_i) · N4 S3 = (‖h_j‖/‖h_i‖)·E_i(h_i) · **N5 = P_R(N4)** · N5n = N5 rescaled to
‖N4‖ · N4s = N4 rescaled to ‖N5‖ (scalar shrinkage) · N6 / N7 / N8 = P_PCA / P_rand / P_clean(N4), each also rescaled to ‖N5‖
(N6m N7m N8m) · N9 P_R(N0), N9n · N10 M2, N11 P_R(N10) · L48 low-dim native editor (rank 48 in R) · RRR48 native RRR rank 48 ·
oracle references O1 = C, O2 = P_R(C), O3 = target patch. Deployment pairs L1→L2, L1→L3, L2→L3; reverse pairs offline.
Rank sweep of N5–N8, O2. Reported: success, retained energy, norm, parameters, FLOPs, fit cost, runtime. **No speed-up is
claimed** (the projection adds a d×48 matmul; nothing is accelerated).

**Primary (H28, decision D):** deployment pairs pooled, weekday + month: N4 − N5 has CI upper ≤ 3 pp **and** mean retained
energy of N4 in R (frac_R_r48) ≤ 10 %. Secondary: N5 − N7m, N5 − N6m, N5 − N8m, N5 − N4s (all > 0 expected only if R is
specific), N0 − N5 (native gap).

## 6. Stage 29 (P0) — dense reference (Qwen2.5-1.5B, FP32)

Candidate layers {2 4 7 9 11 14 16 18 21}; on `calib` 0–99 a layer is valid iff full-patch A ≥ 0.8 with eligible ≥ 0.7.
Pairs (7, 14), (14, 7) primary; (4, 11), (11, 4) secondary (all valid in exploration; the rule is re-applied on calib and
the run records it). Bases at the target layer from edtrain 0–149: B6|G, B1|G, B10|G, B11; ranks 48 / free / 16 / 96.
Conditions A, C, R1, F3 F4 F6 F1x F2x (s), F3 F4 (t); amplitude α ∈ {0.25, 0.5, 0.75, 1} for A, C, R1, F3_B6(s), F3_B6(t).
**Decision E (reference only):** in both primary pairs, at α = 1, rank 48: E1 F3_B6(s) ≥ C − 5 pp; E2 F4_B6(s) ≤ 10 %;
E3 F3_B6(s) − F3_B11(s) and F3_B6(s) − F3_B1(s) CI lower > 0; E4 mean retained energy of s in R ≤ 10 %. E holds iff
E1–E4; partial outcomes are reported per criterion. Within-model comparisons only; a positive E is "possibly general", a
negative E does **not** show loop specificity, and neither bears on a causal role of weight sharing.

## 7. Stage 30 (P1) — denoising

R = B6|G rank 48 at loop 3, pair L1→L3. Clean input y0 ∈ {s (semantic, oracle), N4 (predicted, non-oracle)}; perturbation
e scaled to β‖y0‖, β ∈ {0.1, 0.25, 0.5, 1, 2} (+ β = 0): A isotropic, B training-delta covariance, C inside R, D outside
R (synthetic); **realistic**: E wrong-class delta (loop-1 wrong-class delta of the same test world, S3-transplanted), F
wrong-domain training delta, G independent-editor residual (two editors fit on edtrain 0–95 / 96–191), H low-quality editor
residual (8-world editor − v1 editor). Methods: corrupt y, FP = P_R y, PCA, RAND (rank 48), SHRINK (scalar to ‖P_R y‖),
FPn (P_R y rescaled to ‖y‖), PCAm / RANDm (rescaled to ‖P_R y‖).
**Decision F:** for the realistic types E–H at β ∈ {0.5, 1}, both inputs: FP − corrupt, FP − PCA and FP − SHRINK all have
CI lower > 0 (pooled weekday + month) for a majority (≥ 5 of 8) of the type × β cells per input. Otherwise "no denoising".

## 8. Stage 31 (P1) — intrinsic dimension (descriptive)

(a) Class count: contiguous class blocks, month N ∈ {2 4 6 7 10 12}, weekday N ∈ {2 4 6 7}; per N: B6 (30 worlds), B1
(150 worlds), **B6_fix750** (exactly 750 gradient rows for every N → separates class count from row budget); F3 / F4 (s) and
F3 (t) rank sweep on 300 test worlds per N. (b) Training-world saturation (month): B6 on W ∈ {2 5 10 20 30 60}, B1 on
{5 10 20 30 60 150}: numerical rank (1e-3, 1e-6), energy ranks, F3 at 48 / free. (c) Output candidates (month): B6 with
K ∈ {1 2 4 8 11} margins per state at a fixed 6 600 rows. (d) Joint weekday + month B6. Reported: minimal rank reaching
90 / 95 / 99 % of C (input s) or A (input t) success, retained energy at that rank, spectral k_e90 / k_e99.
The local Jacobian's N−1 row limit is a property of B0; pooled bases are limited by rows / SVD threshold, reported apart.

## 9. Stage 32 (P1) — Ouro-2.6B

confirm5 weekday + month, **300 worlds each**, post, L1→L3 and L3→L1. Conditions A, C, R1; per-item path R (99 % energy),
per-item local; B6|G, B1|G, B10|G (rank 48 and free), B11; F3 F4 F6 F1x F2x (s), F3 F4 (t). Reported: dims, dims / hidden
size (2048), energy, success, projected cosine.
**Decision G:** pooled weekday + month, both pairs averaged: path_item F3(s) ≥ C − 5 pp and F4(s) ≤ 10 %, and B6 F3(s) ≥ C − 5 pp
and F4 ≤ 10 %; secondary: B6|G − B1|G (rank 48) CI lower > 0.

## 10. Statistics

Unit = world. Runs → item (mean over random directions) → world (mean over items and, where pooled, pairs). World-cluster
paired bootstrap, B = 2000, seed 3101, domain-stratified for pooled rows (`looplens.v3.stats`). Primary success =
unconditional (all valid pairs); eligible-only reported. Primary rank 48 fixed in advance; full sweeps reported; no rank or
basis is selected on test worlds. Primary analyses: H26-D, H27, H28; secondary: everything else. Equivalence statements use
the ±3 pp margin on the 95 % CI. No multiplicity correction; the number of secondary contrasts is reported. Seeds:
`seed_for(namespace, domain, stage, i, j, name, rank)` (v3 scheme) for directions; basis seeds `v5-…` strings (fixed).

## 11. Decision cases (all outcomes allowed)

| case | rule |
|---|---|
| A path necessary | H26-D CI lower > 0 pooled and in weekday and in month |
| B simplify | B6 − B3 equivalent (±3 pp) → "midpoint suffices"; B6 − B1 equivalent → "clean suffices"; B6 − B7c / B8 equivalent → "semantic pairing not needed" |
| C general subspace | H27 rule (domain **and** template **and** code) |
| D non-oracle | H28 rule |
| E dense shows it | Stage 29 E1–E4 |
| F denoising | Stage 30 rule |
| G 2.6B replicates | Stage 32 rule |

## 12. What exploration showed (confirm4 worlds, NOT confirmatory; recorded so the confirmation is a test)

* S26 (48 worlds/domain): B6 − B1 (G, rank 48, F3(s)) = +21.7 pp [20.2, 23.2]; B6 − B3 = −0.1 [−0.2, 0.0]; B6 − B5 = 0.0;
  B6 − B7c = +0.3 [0.1, 0.5]; B6 − B8 = 0.0; B6 − B7 = +13.2; B6 − B9 = +20.5; B6 − B2 = +10.2; F3(s) B6 ≈ 99.3 %.
* S27 (48 worlds): template and code-vocabulary transfer ≈ lossless (≤ 1 pp); cross-domain F3(s) losses 14–62 pp;
  mixed basis ≈ native for weekday / month (0.0 / −1.7 pp) but −12 pp for symbol; integer invalid.
* S28 (48 worlds): N4 − N5 ≈ 0–2 pp on deployment pairs with frac_R ≈ 6–8 %; equal-norm random / PCA ≈ 0 %.
* S29: Qwen R1 (radial random) 87–92 % vs C 65–93 % — no direction specificity beyond span(h, t); B6 F3 60–93 %, F4 ≈ 1 %,
  retained energy 8–34 %.
* S30: FP is significantly *worse* than the corrupted input for most realistic types (−1.5 to −12 pp); realistic
  perturbations put 3–7 % of their energy in R — as much as the signal.
* S32 (32 worlds, month): path_item ≈ 19 dims, ≈ 2 % energy, F3 = C, F4 ≈ 0; B6 − B1 ≈ +34 pp at L3.

## 13. Budget, order, stop rule

Cap: 6 new B300 GPU-hours (hard). Spent before freeze ≈ 1.2 GPU-h (smoke + exploration). Confirmation estimates (from
exploration throughput, 300 worlds): S26 0.85, S27 0.5, S28 0.25, S29 0.2, S30 0.2, S31 0.5, S32 0.3 ≈ 2.8 GPU-h (+ queue
overhead). Order: S26, S27, S28, S29 (P0), then S32, S30, S31 (P1). No job is submitted whose estimate would exceed the cap;
cuts in reverse priority order (S31 sweeps first). Every confirmation job verifies `configs/pilot_v5_confirm.json`
(content hash + artifact and code hashes) before loading the model and records the hash in its info file.
