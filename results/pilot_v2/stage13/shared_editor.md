# Stage 13 — low-cost shared editors (post-norm, loops 1–3, v1 test worlds; exploratory)

All methods see the same 192 fit worlds once (M1full: 3× the labels, reference only); λ on validation worlds; rank r = N−1 (M6: 2r). Params = 2·d·rank + 2·d per editor (+ per-loop statistics for M5).

| domain | method | loop 1 | loop 2 | loop 3 | mean | worst loop | Δ mean vs M2 [CI] | params | labelled pairs |
|---|---|---|---|---|---|---|---|---|---|
| month | M1 loop-specific (matched) | 100.0 | 99.8 | 96.7 | 98.8 | 96.7 | +0.1 [-0.0, +0.2] | 147,456 | 2,304 |
| month | M1full loop-specific (all worlds, 3× labels) | 100.0 | 100.0 | 97.1 | 99.0 | 97.1 | +0.3 [+0.2, +0.5] | 147,456 | 6,912 |
| month | M2 shared 1–3 | 100.0 | 99.9 | 96.2 | 98.7 | 96.2 | +0.0 [+0.0, +0.0] | 49,152 | 2,304 |
| month | M3 shared 2–3 | 99.5 | 100.0 | 96.4 | 98.6 | 96.4 | -0.1 [-0.2, +0.1] | 49,152 | 2,304 |
| month | M4 loop-1 + shared 2–3 | 100.0 | 100.0 | 95.9 | 98.6 | 95.9 | -0.1 [-0.2, +0.0] | 98,304 | 2,304 |
| month | M5 shared 1–3 + per-loop centre/scale | 100.0 | 100.0 | 94.2 | 98.1 | 94.2 | -0.6 [-0.8, -0.5] | 55,299 | 2,304 |
| month | M6 shared 1–3, rank 2r | 100.0 | 100.0 | 97.9 | 99.3 | 97.9 | +0.6 [+0.4, +0.7] | 94,208 | 2,304 |
| symbol | M1 loop-specific (matched) | 99.8 | 99.8 | 96.0 | 98.5 | 96.0 | +0.1 [-0.0, +0.2] | 147,456 | 2,304 |
| symbol | M1full loop-specific (all worlds, 3× labels) | 99.8 | 99.8 | 96.2 | 98.6 | 96.2 | +0.1 [+0.0, +0.2] | 147,456 | 6,912 |
| symbol | M2 shared 1–3 | 99.8 | 99.8 | 95.9 | 98.5 | 95.9 | +0.0 [+0.0, +0.0] | 49,152 | 2,304 |
| symbol | M3 shared 2–3 | 91.5 | 99.8 | 96.2 | 95.8 | 91.5 | -2.7 [-2.7, -2.6] | 49,152 | 2,304 |
| symbol | M4 loop-1 + shared 2–3 | 99.8 | 99.8 | 95.9 | 98.5 | 95.9 | +0.0 [-0.0, +0.1] | 98,304 | 2,304 |
| symbol | M5 shared 1–3 + per-loop centre/scale | 99.8 | 99.8 | 95.0 | 98.2 | 95.0 | -0.3 [-0.4, -0.2] | 55,299 | 2,304 |
| symbol | M6 shared 1–3, rank 2r | 99.7 | 99.8 | 96.5 | 98.7 | 96.5 | +0.2 [+0.1, +0.3] | 94,208 | 2,304 |
| weekday | M1 loop-specific (matched) | 99.2 | 98.5 | 94.0 | 97.2 | 94.0 | +0.2 [-0.1, +0.6] | 86,016 | 1,344 |
| weekday | M1full loop-specific (all worlds, 3× labels) | 97.7 | 98.3 | 93.8 | 96.6 | 93.8 | -0.4 [-0.7, -0.1] | 86,016 | 4,032 |
| weekday | M2 shared 1–3 | 99.0 | 98.4 | 93.5 | 97.0 | 93.5 | +0.0 [+0.0, +0.0] | 28,672 | 1,344 |
| weekday | M3 shared 2–3 | 67.3 | 98.7 | 93.4 | 86.5 | 67.3 | -10.5 [-11.1, -10.0] | 28,672 | 1,344 |
| weekday | M4 loop-1 + shared 2–3 | 99.2 | 98.6 | 93.5 | 97.1 | 93.5 | +0.1 [-0.1, +0.3] | 57,344 | 1,344 |
| weekday | M5 shared 1–3 + per-loop centre/scale | 99.0 | 97.2 | 88.7 | 95.0 | 88.7 | -2.0 [-2.4, -1.7] | 34,819 | 1,344 |
| weekday | M6 shared 1–3, rank 2r | 100.0 | 100.0 | 98.7 | 99.6 | 98.7 | +2.6 [+2.2, +3.0] | 53,248 | 1,344 |

* month: 75,600 causal runs, inference 106 s on 1 B300; editor fitting ≤ 5 s each on CPU (see fit_report_*.json)
* symbol: 75,600 causal runs, inference 125 s on 1 B300; editor fitting ≤ 5 s each on CPU (see fit_report_*.json)
* weekday: 44,100 causal runs, inference 43 s on 1 B300; editor fitting ≤ 5 s each on CPU (see fit_report_*.json)
