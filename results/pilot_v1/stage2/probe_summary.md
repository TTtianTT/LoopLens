# Stage 2 — cross-iteration probe summary

Ridge one-vs-rest probes; α chosen on the validation split at the *source* site; locked test split (unseen template families). Accuracy = mean over seeds 42/43/44 (80% training-scene subsamples); 95% CI = cluster bootstrap over test scenes (2000 resamples) of seed-averaged per-sample correctness. A raw / B source-standardised / E L2 = **direct transfer**; C target-centring / D target-standardisation = **unlabelled target-loop calibration** (target training-set statistics, no labels).


## weekday


**explicit P1** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 98.7 | 98.4 | 94.5 | 91.8 |
| it2_post | 97.7 | 99.8 | 100.0 | 100.0 |
| it3_post | 94.7 | 100.0 | 100.0 | 100.0 |
| it4_post | 91.1 | 99.3 | 99.8 | 99.9 |

within-loop mean 99.6; cross-loop mean 97.3; max gap 8.0 pp (it1_post→it4_post, CI 6.3–9.8); mean gap by distance {1.0: 0.4, 2.0: 2.5, 3.0: 7.8}; mean |asymmetry| 0.4 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 98.7 | 98.4 | 97.3 | 97.2 |
| it2_post | 99.8 | 99.8 | 100.0 | 100.0 |
| it3_post | 98.9 | 100.0 | 100.0 | 100.0 |
| it4_post | 99.5 | 99.6 | 99.8 | 99.9 |

within-loop mean 99.6; cross-loop mean 99.2; max gap 2.7 pp (it1_post→it3_post, CI 1.8–3.7); mean gap by distance {1.0: 0.0, 2.0: 0.6, 3.0: 0.9}; mean |asymmetry| 1.0 pp

controls: shuffled-label mean 13.3% (max 28.6); majority 14.3%; input-embedding probe 100.0%

**explicit P2** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 41.1 | 22.3 | 23.1 | 23.1 |
| it2_post | 25.5 | 32.5 | 38.7 | 38.4 |
| it3_post | 23.5 | 29.1 | 59.8 | 74.8 |
| it4_post | 20.6 | 24.9 | 51.3 | 82.0 |

within-loop mean 53.8; cross-loop mean 32.9; max gap 58.9 pp (it1_post→it4_post, CI 54.6–62.9); mean gap by distance {1.0: 11.0, 2.0: 26.4, 3.0: 39.7}; mean |asymmetry| 8.8 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 41.1 | 22.8 | 25.1 | 27.7 |
| it2_post | 29.8 | 32.5 | 39.2 | 48.1 |
| it3_post | 28.4 | 28.7 | 59.8 | 75.0 |
| it4_post | 24.7 | 27.5 | 57.8 | 82.0 |

within-loop mean 53.8; cross-loop mean 36.2; max gap 54.3 pp (it1_post→it4_post, CI 50.2–58.4); mean gap by distance {1.0: 9.1, 2.0: 21.5, 3.0: 35.4}; mean |asymmetry| 10.3 pp

controls: shuffled-label mean 14.1% (max 15.8); majority 14.3%; input-embedding probe 14.3%

**implicit Plast** (label=answer)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 96.2 | 98.4 | 97.5 | 98.1 |
| it2_post | 92.1 | 97.8 | 96.8 | 99.0 |
| it3_post | 33.3 | 65.7 | 90.2 | 99.0 |
| it4_post | 31.4 | 66.0 | 88.9 | 97.5 |

within-loop mean 95.4; cross-loop mean 80.5; max gap 64.8 pp (it4_post→it1_post, CI 51.7–76.2); mean gap by distance {1.0: 4.8, 2.0: 21.4, 3.0: 32.1}; mean |asymmetry| 35.2 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 96.2 | 95.2 | 94.3 | 98.4 |
| it2_post | 96.5 | 97.8 | 96.5 | 98.7 |
| it3_post | 78.7 | 71.7 | 90.2 | 99.0 |
| it4_post | 71.4 | 67.3 | 90.2 | 97.5 |

within-loop mean 95.4; cross-loop mean 88.2; max gap 30.5 pp (it4_post→it2_post, CI 14.9–47.3); mean gap by distance {1.0: 3.4, 2.0: 10.6, 3.0: 11.9}; mean |asymmetry| 18.1 pp

controls: shuffled-label mean 14.5% (max 23.8); majority 14.3%; input-embedding probe 14.3%

**implicit P1** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 99.7 | 95.6 | 92.4 | 93.3 |
| it2_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it3_post | 97.5 | 100.0 | 100.0 | 100.0 |
| it4_post | 90.8 | 99.4 | 100.0 | 100.0 |

within-loop mean 99.9; cross-loop mean 97.4; max gap 8.9 pp (it4_post→it1_post, CI 5.1–14.6); mean gap by distance {1.0: 0.7, 2.0: 2.6, 3.0: 7.8}; mean |asymmetry| 2.1 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 99.7 | 99.4 | 99.4 | 98.4 |
| it2_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it3_post | 98.7 | 100.0 | 100.0 | 100.0 |
| it4_post | 94.3 | 99.7 | 100.0 | 100.0 |

within-loop mean 99.9; cross-loop mean 99.2; max gap 5.4 pp (it4_post→it1_post, CI 0.6–14.3); mean gap by distance {1.0: 0.1, 2.0: 0.5, 3.0: 3.5}; mean |asymmetry| 1.0 pp

controls: shuffled-label mean 14.8% (max 27.6); majority 14.3%; input-embedding probe 100.0%

## month


**explicit P1** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 99.6 | 99.9 | 99.6 | 99.3 |
| it2_post | 98.7 | 100.0 | 100.0 | 100.0 |
| it3_post | 97.6 | 100.0 | 100.0 | 100.0 |
| it4_post | 82.2 | 99.8 | 100.0 | 100.0 |

within-loop mean 99.9; cross-loop mean 98.1; max gap 17.4 pp (it4_post→it1_post, CI 13.7–21.2); mean gap by distance {1.0: 0.2, 2.0: 0.7, 3.0: 9.1}; mean |asymmetry| 3.4 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 99.6 | 100.0 | 100.0 | 100.0 |
| it2_post | 99.2 | 100.0 | 100.0 | 100.0 |
| it3_post | 98.8 | 100.0 | 100.0 | 100.0 |
| it4_post | 99.0 | 100.0 | 100.0 | 100.0 |

within-loop mean 99.9; cross-loop mean 99.7; max gap 0.8 pp (it3_post→it1_post, CI 0.3–1.4); mean gap by distance {1.0: 0.1, 2.0: 0.2, 3.0: 0.3}; mean |asymmetry| 0.5 pp

controls: shuffled-label mean 7.2% (max 12.1); majority 8.3%; input-embedding probe 100.0%

**explicit P2** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 20.7 | 13.3 | 16.4 | 18.9 |
| it2_post | 14.1 | 21.7 | 34.5 | 38.9 |
| it3_post | 11.2 | 20.8 | 49.3 | 58.6 |
| it4_post | 9.8 | 19.2 | 44.5 | 67.3 |

within-loop mean 39.7; cross-loop mean 25.0; max gap 48.4 pp (it1_post→it4_post, CI 42.0–54.6); mean gap by distance {1.0: 7.3, 2.0: 18.3, 3.0: 29.7}; mean |asymmetry| 10.4 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 20.7 | 13.7 | 15.0 | 20.3 |
| it2_post | 15.2 | 21.7 | 33.4 | 44.8 |
| it3_post | 13.1 | 18.8 | 49.3 | 62.2 |
| it4_post | 13.6 | 20.9 | 47.7 | 67.3 |

within-loop mean 39.7; cross-loop mean 26.6; max gap 47.0 pp (it1_post→it4_post, CI 40.7–53.6); mean gap by distance {1.0: 6.5, 2.0: 16.3, 3.0: 27.0}; mean |asymmetry| 10.5 pp

controls: shuffled-label mean 8.3% (max 10.1); majority 8.3%; input-embedding probe 8.3%

**implicit Plast** (label=answer)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 80.3 | 91.7 | 88.0 | 84.7 |
| it2_post | 59.3 | 86.8 | 88.4 | 84.0 |
| it3_post | 54.6 | 92.6 | 93.1 | 92.1 |
| it4_post | 40.7 | 96.3 | 96.1 | 95.6 |

within-loop mean 88.9; cross-loop mean 80.7; max gap 39.6 pp (it4_post→it1_post, CI 24.1–56.0); mean gap by distance {1.0: 2.6, 2.0: 8.2, 3.0: 25.2}; mean |asymmetry| 21.7 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 80.3 | 82.6 | 86.8 | 91.9 |
| it2_post | 73.1 | 86.8 | 86.8 | 85.4 |
| it3_post | 72.2 | 94.2 | 93.1 | 93.8 |
| it4_post | 62.0 | 91.7 | 95.4 | 95.6 |

within-loop mean 88.9; cross-loop mean 84.7; max gap 18.3 pp (it4_post→it1_post, CI 7.2–28.5); mean gap by distance {1.0: 1.6, 2.0: 4.9, 3.0: 11.0}; mean |asymmetry| 11.5 pp

controls: shuffled-label mean 8.4% (max 13.2); majority 8.3%; input-embedding probe 8.3%

**implicit P1** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 100.0 | 99.5 | 98.1 | 97.9 |
| it2_post | 98.6 | 99.1 | 99.1 | 99.3 |
| it3_post | 97.0 | 99.8 | 99.8 | 99.8 |
| it4_post | 99.8 | 100.0 | 100.0 | 100.0 |

within-loop mean 99.7; cross-loop mean 99.1; max gap 3.0 pp (it3_post→it1_post, CI 0.7–5.6); mean gap by distance {1.0: 0.2, 2.0: 1.1, 3.0: 1.2}; mean |asymmetry| 0.9 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 100.0 | 99.8 | 99.8 | 100.0 |
| it2_post | 99.1 | 99.1 | 99.1 | 99.1 |
| it3_post | 100.0 | 100.0 | 99.8 | 99.8 |
| it4_post | 100.0 | 100.0 | 100.0 | 100.0 |

within-loop mean 99.7; cross-loop mean 99.7; max gap 0.9 pp (it2_post→it1_post, CI 0.2–1.6); mean gap by distance {1.0: 0.0, 2.0: 0.0, 3.0: 0.0}; mean |asymmetry| 0.5 pp

controls: shuffled-label mean 8.6% (max 16.7); majority 8.3%; input-embedding probe 100.0%

## integer


**explicit P1** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 99.3 | 95.0 | 87.6 | 85.1 |
| it2_post | 97.2 | 97.4 | 94.6 | 92.8 |
| it3_post | 94.8 | 97.0 | 95.8 | 96.0 |
| it4_post | 80.2 | 96.1 | 96.4 | 95.6 |

within-loop mean 97.0; cross-loop mean 92.7; max gap 19.1 pp (it4_post→it1_post, CI 14.9–23.4); mean gap by distance {1.0: 0.8, 2.0: 4.2, 3.0: 14.8}; mean |asymmetry| 3.4 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 99.3 | 95.0 | 89.6 | 88.6 |
| it2_post | 99.1 | 97.4 | 93.9 | 91.1 |
| it3_post | 99.0 | 97.3 | 95.8 | 95.9 |
| it4_post | 99.1 | 97.3 | 96.5 | 95.6 |

within-loop mean 97.0; cross-loop mean 95.2; max gap 7.0 pp (it1_post→it4_post, CI 4.4–9.7); mean gap by distance {1.0: 0.6, 2.0: 2.7, 3.0: 3.6}; mean |asymmetry| 5.7 pp

controls: shuffled-label mean 4.5% (max 7.5); majority 5.0%; input-embedding probe 50.0%

**explicit P2** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 14.9 | 12.0 | 9.0 | 8.1 |
| it2_post | 11.3 | 13.8 | 14.2 | 13.0 |
| it3_post | 7.3 | 12.9 | 20.2 | 18.5 |
| it4_post | 7.8 | 10.7 | 20.2 | 23.5 |

within-loop mean 18.1; cross-loop mean 12.1; max gap 15.4 pp (it1_post→it4_post, CI 11.7–19.5); mean gap by distance {1.0: 2.9, 2.0: 8.1, 3.0: 11.2}; mean |asymmetry| 1.3 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 14.9 | 13.5 | 12.5 | 12.2 |
| it2_post | 13.7 | 13.8 | 14.8 | 16.0 |
| it3_post | 12.2 | 16.3 | 20.2 | 18.9 |
| it4_post | 11.4 | 14.0 | 21.0 | 23.5 |

within-loop mean 18.1; cross-loop mean 14.7; max gap 11.3 pp (it1_post→it4_post, CI 8.0–15.1); mean gap by distance {1.0: 1.4, 2.0: 4.4, 3.0: 7.4}; mean |asymmetry| 1.2 pp

controls: shuffled-label mean 5.0% (max 5.9); majority 5.0%; input-embedding probe 5.0%

## symbol


**explicit P1** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it2_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it3_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it4_post | 100.0 | 100.0 | 100.0 | 100.0 |

within-loop mean 100.0; cross-loop mean 100.0; max gap 0.0 pp (it1_post→it2_post, CI 0.0–0.0); mean gap by distance {1.0: 0.0, 2.0: 0.0, 3.0: 0.0}; mean |asymmetry| 0.0 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it2_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it3_post | 100.0 | 100.0 | 100.0 | 100.0 |
| it4_post | 100.0 | 100.0 | 100.0 | 100.0 |

within-loop mean 100.0; cross-loop mean 100.0; max gap 0.0 pp (it1_post→it2_post, CI 0.0–0.0); mean gap by distance {1.0: 0.0, 2.0: 0.0, 3.0: 0.0}; mean |asymmetry| 0.0 pp

controls: shuffled-label mean 6.4% (max 13.4); majority 8.3%; input-embedding probe 100.0%

**explicit P2** (label=class)


raw: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 64.6 | 45.9 | 53.8 | 58.1 |
| it2_post | 48.3 | 90.1 | 99.6 | 100.0 |
| it3_post | 9.8 | 71.5 | 99.8 | 100.0 |
| it4_post | 13.5 | 69.3 | 99.0 | 99.8 |

within-loop mean 88.6; cross-loop mean 64.1; max gap 54.8 pp (it3_post→it1_post, CI 48.0–61.2); mean gap by distance {1.0: 13.4, 2.0: 30.3, 3.0: 46.4}; mean |asymmetry| 25.1 pp

tgt_ctr: rows = trained at, cols = tested at (post-norm loops)

| | it1_post | it2_post | it3_post | it4_post |
|---|---|---|---|---|
| it1_post | 64.6 | 51.7 | 64.1 | 68.8 |
| it2_post | 55.1 | 90.1 | 100.0 | 100.0 |
| it3_post | 32.3 | 78.6 | 99.8 | 100.0 |
| it4_post | 25.4 | 72.5 | 99.1 | 99.8 |

within-loop mean 88.6; cross-loop mean 70.6; max gap 39.2 pp (it4_post→it1_post, CI 32.7–45.7); mean gap by distance {1.0: 10.0, 2.0: 21.4, 3.0: 35.1}; mean |asymmetry| 21.4 pp

controls: shuffled-label mean 7.7% (max 10.4); majority 8.3%; input-embedding probe 8.3%

## Template generalisation control (same site, seed 42)

| domain   | kind     | position   | site     |   seen-template-heldout-scenes |   unseen-template-test |
|:---------|:---------|:-----------|:---------|-------------------------------:|-----------------------:|
| integer  | explicit | P1         | emb      |                          0.5   |                  0.5   |
| integer  | explicit | P1         | it1_post |                          1     |                  0.994 |
| integer  | explicit | P1         | it2_post |                          1     |                  0.976 |
| integer  | explicit | P1         | it3_post |                          1     |                  0.959 |
| integer  | explicit | P1         | it4_post |                          1     |                  0.952 |
| integer  | explicit | P2         | emb      |                          0.05  |                  0.05  |
| integer  | explicit | P2         | it1_post |                          0.229 |                  0.14  |
| integer  | explicit | P2         | it2_post |                          0.325 |                  0.146 |
| integer  | explicit | P2         | it3_post |                          0.271 |                  0.178 |
| integer  | explicit | P2         | it4_post |                          0.389 |                  0.249 |
| month    | explicit | P1         | emb      |                          1     |                  1     |
| month    | explicit | P1         | it1_post |                          1     |                  0.997 |
| month    | explicit | P1         | it2_post |                          1     |                  1     |
| month    | explicit | P1         | it3_post |                          1     |                  1     |
| month    | explicit | P1         | it4_post |                          1     |                  1     |
| month    | explicit | P2         | emb      |                          0.083 |                  0.083 |
| month    | explicit | P2         | it1_post |                          0.39  |                  0.21  |
| month    | explicit | P2         | it2_post |                          0.314 |                  0.208 |
| month    | explicit | P2         | it3_post |                          0.614 |                  0.515 |
| month    | explicit | P2         | it4_post |                          0.723 |                  0.671 |
| month    | implicit | P1         | emb      |                          1     |                  1     |
| month    | implicit | P1         | it1_post |                          1     |                  1     |
| month    | implicit | P1         | it2_post |                          1     |                  0.993 |
| month    | implicit | P1         | it3_post |                          1     |                  1     |
| month    | implicit | P1         | it4_post |                          1     |                  1     |
| month    | implicit | Plast      | emb      |                          0.083 |                  0.083 |
| month    | implicit | Plast      | it1_post |                          1     |                  0.708 |
| month    | implicit | Plast      | it2_post |                          1     |                  0.875 |
| month    | implicit | Plast      | it3_post |                          1     |                  0.896 |
| month    | implicit | Plast      | it4_post |                          1     |                  0.944 |
| symbol   | explicit | P1         | emb      |                          1     |                  1     |
| symbol   | explicit | P1         | it1_post |                          1     |                  1     |
| symbol   | explicit | P1         | it2_post |                          1     |                  1     |
| symbol   | explicit | P1         | it3_post |                          1     |                  1     |
| symbol   | explicit | P1         | it4_post |                          1     |                  1     |
| symbol   | explicit | P2         | emb      |                          0.083 |                  0.083 |
| symbol   | explicit | P2         | it1_post |                          0.917 |                  0.626 |
| symbol   | explicit | P2         | it2_post |                          0.856 |                  0.9   |
| symbol   | explicit | P2         | it3_post |                          0.989 |                  0.999 |
| symbol   | explicit | P2         | it4_post |                          1     |                  0.996 |
| weekday  | explicit | P1         | emb      |                          1     |                  1     |
| weekday  | explicit | P1         | it1_post |                          1     |                  0.993 |
| weekday  | explicit | P1         | it2_post |                          1     |                  0.993 |
| weekday  | explicit | P1         | it3_post |                          1     |                  1     |
| weekday  | explicit | P1         | it4_post |                          1     |                  1     |
| weekday  | explicit | P2         | emb      |                          0.143 |                  0.143 |
| weekday  | explicit | P2         | it1_post |                          0.683 |                  0.423 |
| weekday  | explicit | P2         | it2_post |                          0.429 |                  0.318 |
| weekday  | explicit | P2         | it3_post |                          0.817 |                  0.632 |
| weekday  | explicit | P2         | it4_post |                          0.913 |                  0.826 |
| weekday  | implicit | P1         | emb      |                          1     |                  1     |
| weekday  | implicit | P1         | it1_post |                          1     |                  1     |
| weekday  | implicit | P1         | it2_post |                          1     |                  1     |
| weekday  | implicit | P1         | it3_post |                          1     |                  1     |
| weekday  | implicit | P1         | it4_post |                          1     |                  1     |
| weekday  | implicit | Plast      | emb      |                          0.143 |                  0.143 |
| weekday  | implicit | Plast      | it1_post |                          0.98  |                  0.952 |
| weekday  | implicit | Plast      | it2_post |                          1     |                  0.981 |
| weekday  | implicit | Plast      | it3_post |                          1     |                  0.895 |
| weekday  | implicit | Plast      | it4_post |                          1     |                  0.981 |

## Logistic-regression check (seed 42, post-norm, standardised; C on validation)

| domain   | position   | preproc   | src      |   it1_post |   it2_post |   it3_post |   it4_post |
|:---------|:-----------|:----------|:---------|-----------:|-----------:|-----------:|-----------:|
| integer  | P1         | src_std   | it1_post |      1     |      1     |      0.979 |      0.984 |
| integer  | P1         | src_std   | it2_post |      0.999 |      1     |      1     |      1     |
| integer  | P1         | src_std   | it3_post |      0.979 |      0.994 |      0.998 |      0.998 |
| integer  | P1         | src_std   | it4_post |      0.95  |      0.989 |      0.996 |      0.998 |
| integer  | P1         | tgt_std   | it1_post |      1     |      1     |      0.999 |      0.995 |
| integer  | P1         | tgt_std   | it2_post |      0.999 |      1     |      0.999 |      0.998 |
| integer  | P1         | tgt_std   | it3_post |      0.988 |      0.999 |      0.998 |      0.999 |
| integer  | P1         | tgt_std   | it4_post |      0.988 |      0.999 |      0.998 |      0.998 |
| integer  | P2         | src_std   | it1_post |      0.144 |      0.106 |      0.098 |      0.079 |
| integer  | P2         | src_std   | it2_post |      0.089 |      0.151 |      0.128 |      0.119 |
| integer  | P2         | src_std   | it3_post |      0.066 |      0.131 |      0.201 |      0.168 |
| integer  | P2         | src_std   | it4_post |      0.051 |      0.116 |      0.174 |      0.182 |
| integer  | P2         | tgt_std   | it1_post |      0.144 |      0.146 |      0.146 |      0.135 |
| integer  | P2         | tgt_std   | it2_post |      0.124 |      0.151 |      0.141 |      0.161 |
| integer  | P2         | tgt_std   | it3_post |      0.109 |      0.161 |      0.201 |      0.184 |
| integer  | P2         | tgt_std   | it4_post |      0.122 |      0.15  |      0.178 |      0.182 |
| month    | P1         | src_std   | it1_post |      1     |      1     |      1     |      1     |
| month    | P1         | src_std   | it2_post |      1     |      1     |      1     |      1     |
| month    | P1         | src_std   | it3_post |      1     |      1     |      1     |      1     |
| month    | P1         | src_std   | it4_post |      1     |      1     |      1     |      1     |
| month    | P1         | tgt_std   | it1_post |      1     |      1     |      1     |      1     |
| month    | P1         | tgt_std   | it2_post |      1     |      1     |      1     |      1     |
| month    | P1         | tgt_std   | it3_post |      1     |      1     |      1     |      1     |
| month    | P1         | tgt_std   | it4_post |      1     |      1     |      1     |      1     |
| month    | P2         | src_std   | it1_post |      0.207 |      0.122 |      0.137 |      0.168 |
| month    | P2         | src_std   | it2_post |      0.134 |      0.188 |      0.293 |      0.347 |
| month    | P2         | src_std   | it3_post |      0.118 |      0.193 |      0.484 |      0.524 |
| month    | P2         | src_std   | it4_post |      0.107 |      0.171 |      0.454 |      0.674 |
| month    | P2         | tgt_std   | it1_post |      0.207 |      0.131 |      0.141 |      0.18  |
| month    | P2         | tgt_std   | it2_post |      0.152 |      0.188 |      0.321 |      0.442 |
| month    | P2         | tgt_std   | it3_post |      0.131 |      0.183 |      0.484 |      0.589 |
| month    | P2         | tgt_std   | it4_post |      0.14  |      0.198 |      0.466 |      0.674 |
| symbol   | P1         | src_std   | it1_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | src_std   | it2_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | src_std   | it3_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | src_std   | it4_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | tgt_std   | it1_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | tgt_std   | it2_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | tgt_std   | it3_post |      1     |      1     |      1     |      1     |
| symbol   | P1         | tgt_std   | it4_post |      1     |      1     |      1     |      1     |
| symbol   | P2         | src_std   | it1_post |      0.583 |      0.582 |      0.708 |      0.762 |
| symbol   | P2         | src_std   | it2_post |      0.391 |      0.866 |      0.984 |      0.999 |
| symbol   | P2         | src_std   | it3_post |      0.266 |      0.821 |      1     |      1     |
| symbol   | P2         | src_std   | it4_post |      0.171 |      0.757 |      1     |      1     |
| symbol   | P2         | tgt_std   | it1_post |      0.583 |      0.653 |      0.869 |      0.894 |
| symbol   | P2         | tgt_std   | it2_post |      0.455 |      0.866 |      0.99  |      1     |
| symbol   | P2         | tgt_std   | it3_post |      0.479 |      0.875 |      1     |      1     |
| symbol   | P2         | tgt_std   | it4_post |      0.49  |      0.851 |      1     |      1     |
| weekday  | P1         | src_std   | it1_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | src_std   | it2_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | src_std   | it3_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | src_std   | it4_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | tgt_std   | it1_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | tgt_std   | it2_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | tgt_std   | it3_post |      1     |      1     |      1     |      1     |
| weekday  | P1         | tgt_std   | it4_post |      1     |      1     |      1     |      1     |
| weekday  | P2         | src_std   | it1_post |      0.454 |      0.222 |      0.199 |      0.226 |
| weekday  | P2         | src_std   | it2_post |      0.246 |      0.317 |      0.338 |      0.327 |
| weekday  | P2         | src_std   | it3_post |      0.237 |      0.244 |      0.61  |      0.708 |
| weekday  | P2         | src_std   | it4_post |      0.149 |      0.207 |      0.494 |      0.823 |
| weekday  | P2         | tgt_std   | it1_post |      0.454 |      0.244 |      0.247 |      0.289 |
| weekday  | P2         | tgt_std   | it2_post |      0.305 |      0.317 |      0.372 |      0.448 |
| weekday  | P2         | tgt_std   | it3_post |      0.263 |      0.286 |      0.61  |      0.762 |
| weekday  | P2         | tgt_std   | it4_post |      0.263 |      0.29  |      0.582 |      0.823 |

## Implicit task: model's own answer (final readout, argmax over class first-tokens)

| domain   | split   |   n |   model_acc |   predicts_mentioned |
|:---------|:--------|----:|------------:|---------------------:|
| weekday  | train   | 245 |       0.914 |                0     |
| weekday  | val     |  70 |       0.886 |                0     |
| weekday  | test    | 105 |       0.895 |                0     |
| month    | train   | 336 |       0.997 |                0     |
| month    | val     |  96 |       1     |                0     |
| month    | test    | 144 |       0.667 |                0.007 |
