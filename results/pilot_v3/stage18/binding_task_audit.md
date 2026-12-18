# Stage 18 binding-task audit (Pilot v3)

Task: N entities are each bound to one attribute in the context; the question names one entity ("The selected person is {Q}."), and the answer is that entity's attribute. Counterfactual = the same world with Q's attribute swapped with the attribute of another entity (the two context tokens differ; the question and suffix are identical).

## 1. Clean and counterfactual accuracy (calibration worlds, `bcalib`)

| template | N | items | clean acc | cf acc | eligible | chance |
|---|---|---|---|---|---|---|
| B1 | 2 | 200 | 0.995 | 1.000 | 0.995 | 0.50 |
| B1 | 3 | 300 | 1.000 | 1.000 | 1.000 | 0.33 |
| B1 | 4 | 400 | 0.995 | 0.995 | 0.990 | 0.25 |
| B2 | 2 | 200 | 0.990 | 0.990 | 0.990 | 0.50 |
| B2 | 3 | 300 | 1.000 | 0.993 | 0.993 | 0.33 |
| B2 | 4 | 400 | 1.000 | 1.000 | 1.000 | 0.25 |

Chosen: B2 (pets), N = 4 (the hardest calibrated setting with clean/cf accuracy ≥ 0.99).

## 2. Patch screen 1: question-entity and suffix positions (replace the source state with the counterfactual state)

| patch | scope | loop 1 | loop 2 | loop 3 |
|---|---|---|---|---|
| query_entity | a_single | 0.0% | 0.0% | 0.0% |
| suffix_+1 | a_single | 0.0% | 0.0% | 0.0% |
| suffix_+2 | a_single | 0.0% | 0.0% | 0.0% |
| suffix_+3 | a_single | 0.0% | 0.0% | 0.0% |
| suffix_+4 | a_single | 0.0% | 0.0% | 0.0% |
| suffix_+5 | a_single | 0.0% | 0.0% | 0.0% |
| final | a_single | 0.0% | 0.0% | 0.0% |
| query+suffix | b_multi | 0.0% | 0.0% | 0.0% |
| persistent_query_entity | c_persistent | 0.0% | 0.0% | 0.0% |
| persistent_final | c_persistent | 0.0% | 0.0% | 0.0% |
| post_binding_span | d_full | 100.0% | 100.0% | 100.0% |

Every single-position, multi-position and persistent patch over the question entity and the suffix leaves the answer unchanged (0% causal success, source retained ≈ 100%). Only replacing the whole post-binding span (which contains the changed context tokens) works — and that is a prefix replacement, not a local semantic write.

## 3. Patch screen 2: the binding region (amendment, recorded in PILOT_V3_PLAN.md before any transfer run)

| patch | lexical? | scope | loop 1 | loop 2 | loop 3 |
|---|---|---|---|---|---|
| q_attr | yes | single | 99.75% | 98.25% | 98.50% |
| h_attr | yes | single | 0.00% | 0.25% | 0.75% |
| q_attr_next | no | single | 0.00% | 0.00% | 0.00% |
| h_attr_next | no | single | 0.00% | 0.00% | 0.00% |
| attr_pair | yes | multi | 99.75% | 99.75% | 99.50% |
| attr_next_pair | no | multi | 0.00% | 0.00% | 0.00% |
| span_minus_attrs | no | multi | 0.00% | 0.00% | 0.00% |
| persistent_q_attr_next | no | persistent | 0.00% | 0.00% | 0.00% |
| persistent_attr_pair | yes | persistent | 100.00% | 99.75% | 99.50% |

Only positions that hold the changed attribute token itself (q_attr, and pairs containing it) mediate. All non-lexical positions (the token after the attribute, the full span without the attribute tokens, persistent patches over all later loops) give 0%. Mediator rule (non-lexical only): **no mediator → Stage 18 non-lexical test = INCONCLUSIVE** (frozen before transfer runs).

## 4. Linear decodability of the answer (ridge readers, btrain → bcalib; chance 25%)

Within-loop vs cross-loop accuracy of a reader trained at loop r and applied to states of loop s:

- `q_attr` (lexical): within-loop 100.0%, cross-loop 100.0–100.0%
- `h_attr` (lexical): within-loop 49.3%, cross-loop 39.8–49.0%
- `q_attr_next` (non-lexical): within-loop 100.0%, cross-loop 25.5–62.3%
- `h_attr_next` (non-lexical): within-loop 49.2%, cross-loop 23.8–34.0%
- `qpos` (non-lexical): within-loop 99.8%, cross-loop 33.2–64.5%
- `final` (non-lexical): within-loop 99.9%, cross-loop 21.2–97.5%
- query position +0: within-loop 99.8%, cross-loop 33.2–64.5%
- query position +1: within-loop 97.6%, cross-loop 24.0–32.8%
- query position +2: within-loop 90.2%, cross-loop 24.2–34.5%
- query position +3: within-loop 96.6%, cross-loop 24.8–30.0%
- query position +4: within-loop 93.3%, cross-loop 25.0–36.5%
- query position +5: within-loop 98.9%, cross-loop 25.0–84.5%
- query position +6 (final): within-loop 99.9%, cross-loop 21.2–97.5%

The answer is linearly decodable from the question/suffix states (so the information is present), but those states are not causally sufficient (patch 0%), consistent with the answer being re-read from the context attribute tokens through attention at later positions. Decodability without causal sufficiency is exactly why a reader-based success criterion would be misleading here.

## 5. What was run instead (labelled lexical replication, never used for Case F)

Editors/transplants at the attribute token (q_attr) — a lexical position. Results below are a replication of the lexical codebook finding in a different template, not evidence about non-lexical binding.

### exploration (bcalib, 100 worlds)

| condition | L1→L3 | L2→L3 | L3→L1 |
|---|---|---|---|
| C5_target_patch | 98.5 [97.2, 99.5] | 98.5 [97.2, 99.5] | 99.8 [99.2, 100.0] |
| N0_native | 98.0 [96.5, 99.2] | 98.0 [96.5, 99.2] | 99.8 [99.2, 100.0] |
| C2_direct | 97.5 [96.0, 98.8] | 98.5 [97.2, 99.5] | 98.8 [97.5, 99.8] |
| C3_pred_transplant | 75.0 [75.0, 75.0] | 98.0 [96.5, 99.2] | 99.8 [99.2, 100.0] |
| C4_src_oracle | 74.5 [73.8, 75.0] | 96.2 [94.5, 98.0] | 99.5 [98.8, 100.0] |
| C7_nm_src_oracle | 98.2 [96.8, 99.2] | 98.0 [96.5, 99.2] | 99.5 [98.8, 100.0] |
| E_cos_random | 81.2 [79.2, 83.2] | 92.1 [90.2, 94.1] | 89.4 [87.6, 91.2] |
| D_random_nm | 2.1 [1.2, 3.0] | 1.6 [0.8, 2.6] | 0.9 [0.4, 1.6] |
| F_wrong_attr_nm | 0.5 [0.0, 1.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

- C7_nm_src_oracle − E_cos_random: +11.0 pp [+9.4, +12.6] (n = 100 worlds)
- C3_pred_transplant − N0_native: -7.7 pp [-8.2, -7.0] (n = 100 worlds)
- C2_direct − N0_native: -0.3 pp [-0.8, +0.1] (n = 100 worlds)
- C7_nm_src_oracle − C4_src_oracle: +8.5 pp [+7.8, +9.1] (n = 100 worlds)
- C5_target_patch − C7_nm_src_oracle: +0.3 pp [+0.1, +0.7] (n = 100 worlds)
- E_cos_random − D_random_nm: +86.0 pp [+84.3, +87.7] (n = 100 worlds)
- C7_nm_src_oracle − F_wrong_attr_nm: +98.4 pp [+97.4, +99.2] (n = 100 worlds)

### confirmation (bconfirm3)

| condition | L1→L3 | L2→L3 | L3→L1 |
|---|---|---|---|
| C5_target_patch | 97.6 [96.7, 98.3] | 97.6 [96.7, 98.3] | 99.2 [98.8, 99.7] |
| N0_native | 97.8 [97.0, 98.6] | 97.8 [97.0, 98.6] | 99.0 [98.4, 99.5] |
| C2_direct | 97.2 [96.3, 98.1] | 98.2 [97.5, 98.9] | 98.0 [97.2, 98.7] |
| C3_pred_transplant | 74.7 [74.3, 74.9] | 98.2 [97.4, 98.8] | 99.5 [99.1, 99.8] |
| C4_src_oracle | 74.2 [73.7, 74.7] | 96.3 [95.3, 97.2] | 99.3 [98.8, 99.8] |
| C7_nm_src_oracle | 98.3 [97.6, 99.0] | 98.4 [97.7, 99.1] | 98.8 [98.2, 99.4] |
| E_cos_random | 81.2 [80.0, 82.3] | 92.5 [91.4, 93.6] | 88.5 [87.4, 89.5] |
| D_random_nm | 2.6 [1.9, 3.3] | 3.1 [2.4, 3.9] | 0.6 [0.3, 0.9] |
| F_wrong_attr_nm | 0.1 [0.0, 0.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

- C7_nm_src_oracle − E_cos_random: +11.1 pp [+10.2, +12.0] (n = 300 worlds)
- C3_pred_transplant − N0_native: -7.4 pp [-7.9, -7.0] (n = 300 worlds)
- C2_direct − N0_native: -0.4 pp [-0.8, -0.1] (n = 300 worlds)
- C7_nm_src_oracle − C4_src_oracle: +8.6 pp [+8.1, +9.1] (n = 300 worlds)
- C5_target_patch − C7_nm_src_oracle: -0.4 pp [-0.8, -0.1] (n = 300 worlds)
- E_cos_random − D_random_nm: +85.3 pp [+84.2, +86.3] (n = 300 worlds)
- C7_nm_src_oracle − F_wrong_attr_nm: +98.5 pp [+97.9, +99.0] (n = 300 worlds)

## 6. Verdict

- Non-lexical context-dependent binding transfer (Case F): **INCONCLUSIVE** — no non-lexical position is a causal mediator in Ouro-1.4B for this task, so there is no local state to transfer. Simplifying the task further was not attempted (brief).
- Lexical replication at the attribute token: reported under Case G (lexical-only).
