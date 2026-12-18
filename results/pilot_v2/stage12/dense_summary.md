# Stage 12 — dense Transformer reference (Qwen2.5-1.5B, weekday codebook T2)

Model `Qwen/Qwen2.5-1.5B@8faed76`, 28 layers, d = 1536. Quarter-boundary sites ['it1_L07', 'it1_L14', 'it1_L21', 'it1_L28'] ('end'), mid-quarter sites ['it1_L04', 'it1_L11', 'it1_L18', 'it1_L25'] ('mid'). Calibration clean accuracy 91.4% (eligible 83.6%). **Reference only**: not matched in size, depth, training data or objective.

## Pooled causal success (%) over ordered pairs among quarters/loops 1–3 whose TARGET site is a valid causal mediator

Valid Qwen targets (native and target patch ≥ 80%): [('end', 1), ('end', 2), ('mid', 1), ('mid', 2)]. The quarter-3 end site (layer 21) and the mid-quarter-3 site (layer 18; native 40%) are not valid: by then the query token no longer carries the answer to the output position. All Ouro targets (loops 1–3) are valid.

| condition | Ouro post | Ouro L12 | Qwen quarter-end | Qwen mid-quarter |
|---|---|---|---|---|
| C1_native | 96.6 | 94.0 | 90.5 | 92.0 |
| C2_direct | 59.3 | 72.2 | 62.3 | 68.3 |
| C3_pred_transplant | 84.9 | 94.0 | 76.2 | 81.6 |
| C4_oracle_src_delta | 95.3 | 99.9 | 80.0 | 85.8 |
| C7_nm_oracle_src | 99.7 | 100.0 | 82.1 | 90.3 |
| C5_target_patch | 99.9 | 100.0 | 92.3 | 92.3 |

## Per pair (Qwen)

| site group | src→tgt | C2 direct | C3 transplant | C4 oracle src δ | C7 norm-matched | native (tgt) | target patch |
|---|---|---|---|---|---|---|---|
| end | Q1→Q2 | 35.0 | 37.0 | 47.0 | 60.7 | 89.0 | 92.5 |
| end | Q1→Q3 | 1.5 | 1.5 | 1.5 | 1.5 | 1.4 | 1.5 |
| end | Q2→Q1 | 63.6 | 92.0 | 92.0 | 92.0 | 92.0 | 92.1 |
| end | Q2→Q3 | 1.6 | 1.5 | 1.5 | 1.6 | 1.4 | 1.5 |
| end | Q3→Q1 | 90.9 | 91.2 | 90.7 | 91.8 | 92.0 | 92.1 |
| end | Q3→Q2 | 59.6 | 84.6 | 90.4 | 83.8 | 89.0 | 92.5 |
| mid | Q1→Q2 | 70.0 | 65.1 | 65.4 | 83.8 | 91.8 | 92.4 |
| mid | Q1→Q3 | 2.0 | 1.7 | 1.7 | 1.8 | 40.3 | 86.4 |
| mid | Q2→Q1 | 91.5 | 92.2 | 92.3 | 92.4 | 92.3 | 92.1 |
| mid | Q2→Q3 | 2.5 | 2.0 | 2.3 | 3.2 | 40.3 | 86.4 |
| mid | Q3→Q1 | 55.5 | 82.7 | 92.1 | 91.7 | 92.3 | 92.1 |
| mid | Q3→Q2 | 56.1 | 86.2 | 93.1 | 93.3 | 91.8 | 92.4 |

## Readers (query token; input-embedding baseline 100.0%)

* end: within 100.0%, cross (q1–q3) mean 100.0%, worst 100.0%
* mid: within 100.0%, cross (q1–q3) mean 100.0%, worst 100.0%

## Norms and update cosine across quarters (same relative layer offset, centred)

Mean ‖h‖ at the query token by layer: 1, 22, 25, 36, 36, 39, 42, 44, 46, 46, 48, 47, 54, 58, 61, 62, 64, 70, 72, 72, 79, 85, 103, 124, 153, 195, 203, 223, 263

| quarters | update cos (centred) | state cos (centred) | first layer of quarter |
|---|---|---|---|
| Q1–Q2 | 0.02 | 0.73 | 0.08 |
| Q1–Q3 | 0.00 | 0.64 | -0.00 |
| Q1–Q4 | 0.03 | 0.57 | 0.33 |
| Q2–Q3 | -0.02 | 0.76 | -0.01 |
| Q2–Q4 | 0.00 | 0.63 | 0.03 |
| Q3–Q4 | -0.03 | 0.66 | -0.02 |
