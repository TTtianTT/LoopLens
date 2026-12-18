# Stage 3 — editor diagnostics and cross-iteration editor transfer

Data: Stage-1 explicit minimal pairs at P1; editors trained on the train split (80% scene subsamples, seeds 42/43/44), λ per rank chosen by validation MSE at the source site; frozen target-site readers (ridge, trained on clean train states). Success = reader at the target site outputs the successor class. CIs: cluster bootstrap over test scenes (2000), seed-averaged per-sample success; native−direct paired.

## Fit diagnostics (seed-mean)

Rank constraint: numerical rank of L·R equals the nominal rank in all fits: `True`; closed form verified against brute-force optimisation (`tests/test_rrr.py`).


### weekday (reference rank N−1 = 6)

| site     |   rank |   train_r2 |   val_r2 |   lam_rel |   state_norm |   delta_norm |
|:---------|-------:|-----------:|---------:|----------:|-------------:|-------------:|
| it1_L12  |      0 |      0     |    0     |       0   |        6.346 |        2.647 |
| it1_L12  |      6 |      0.804 |    0.749 |       0.1 |        6.346 |        2.647 |
| it1_L12  |     32 |      0.877 |    0.776 |       1   |        6.346 |        2.647 |
| it1_post |      0 |      0     |    0     |       0   |       27.214 |        7.996 |
| it1_post |      6 |      0.557 |    0.421 |       1   |       27.214 |        7.996 |
| it1_post |     32 |      0.705 |    0.403 |       1   |       27.214 |        7.996 |
| it2_L12  |      0 |      0     |    0     |       0   |        8.014 |        3.225 |
| it2_L12  |      6 |      0.785 |    0.72  |       1   |        8.014 |        3.225 |
| it2_L12  |     32 |      0.865 |    0.715 |       1   |        8.014 |        3.225 |
| it2_post |      0 |      0     |    0     |       0   |       40.705 |       10.71  |
| it2_post |      6 |      0.573 |    0.454 |       1   |       40.705 |       10.71  |
| it2_post |     32 |      0.718 |    0.462 |       1   |       40.705 |       10.71  |
| it3_L12  |      0 |      0     |    0     |       0   |        8.85  |        3.574 |
| it3_L12  |      6 |      0.813 |    0.76  |       1   |        8.85  |        3.574 |
| it3_L12  |     32 |      0.881 |    0.769 |       1   |        8.85  |        3.574 |
| it3_post |      0 |      0     |    0     |       0   |       42.618 |       11.319 |
| it3_post |      6 |      0.627 |    0.547 |       1   |       42.618 |       11.319 |
| it3_post |     32 |      0.756 |    0.568 |       1   |       42.618 |       11.319 |
| it4_L12  |      0 |      0     |    0     |       0   |        9.274 |        3.711 |
| it4_L12  |      6 |      0.843 |    0.814 |       1   |        9.274 |        3.711 |
| it4_L12  |     32 |      0.902 |    0.831 |       1   |        9.274 |        3.711 |
| it4_post |      0 |      0     |    0     |       0   |       42.906 |       11.283 |
| it4_post |      6 |      0.681 |    0.606 |       0.7 |       42.906 |       11.283 |
| it4_post |     32 |      0.797 |    0.644 |       1   |       42.906 |       11.283 |

Validation-MSE-selected rank per site (not used for headline numbers): it1_L12: 16, it1_post: 6, it2_L12: 16, it2_post: 8, it3_L12: 16, it3_post: 16, it4_L12: 32, it4_post: 32

## Transfer at reference rank (rows: trained at; native = diagonal)


### weekday · post

| trained at → applied at | native | direct [95% CI] | native−direct [95% CI] | scalar norm-match gain [CI] | 2-step native / direct |
|---|---|---|---|---|---|
| it2_post → it1_post | 90.2 | 79.4 [76.7, 82.1] | +10.8 [+8.6, +13.0] | -0.6 [-1.4, +0.2] | 80.8 / 74.4 |
| it3_post → it1_post | 90.2 | 68.8 [65.5, 72.4] | +21.4 [+18.8, +23.9] | +1.9 [+0.9, +3.0] | 80.8 / 65.7 |
| it4_post → it1_post | 90.2 | 62.6 [59.5, 65.9] | +27.6 [+24.9, +30.2] | +2.7 [+1.0, +4.3] | 80.8 / 56.3 |
| it1_post → it2_post | 99.3 | 85.3 [82.7, 87.8] | +14.0 [+11.5, +16.6] | +4.6 [+2.8, +6.5] | 97.7 / 79.3 |
| it3_post → it2_post | 99.3 | 99.3 [98.7, 99.7] | +0.0 [-0.3, +0.4] | -0.0 [-0.1, +0.0] | 97.7 / 97.7 |
| it4_post → it2_post | 99.3 | 98.1 [97.1, 98.9] | +1.2 [+0.6, +1.8] | -0.0 [-0.2, +0.1] | 97.7 / 96.1 |
| it1_post → it3_post | 99.1 | 79.8 [77.0, 82.7] | +19.3 [+16.5, +22.0] | +3.0 [+1.5, +4.5] | 99.4 / 75.2 |
| it2_post → it3_post | 99.1 | 98.3 [97.0, 99.3] | +0.8 [+0.2, +1.5] | +0.2 [+0.0, +0.4] | 99.4 / 98.7 |
| it4_post → it3_post | 99.1 | 98.6 [97.6, 99.5] | +0.5 [+0.1, +0.9] | +0.0 [+0.0, +0.0] | 99.4 / 99.3 |
| it1_post → it4_post | 100.0 | 79.6 [76.6, 82.4] | +20.4 [+17.6, +23.4] | +4.2 [+2.5, +5.7] | 99.8 / 75.2 |
| it2_post → it4_post | 100.0 | 99.2 [98.6, 99.7] | +0.8 [+0.3, +1.3] | +0.0 [+0.0, +0.0] | 99.8 / 98.2 |
| it3_post → it4_post | 100.0 | 99.6 [99.2, 99.9] | +0.4 [+0.1, +0.7] | +0.0 [+0.0, +0.0] | 99.8 / 99.3 |

### weekday · L12

| trained at → applied at | native | direct [95% CI] | native−direct [95% CI] | scalar norm-match gain [CI] | 2-step native / direct |
|---|---|---|---|---|---|
| it2_L12 → it1_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it3_L12 → it1_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it4_L12 → it1_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it1_L12 → it2_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it3_L12 → it2_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it4_L12 → it2_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it1_L12 → it3_L12 | 100.0 | 99.8 [99.5, 100.0] | +0.2 [+0.0, +0.5] | +0.2 [+0.0, +0.5] | 100.0 / 100.0 |
| it2_L12 → it3_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it4_L12 → it3_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it1_L12 → it4_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it2_L12 → it4_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |
| it3_L12 → it4_L12 | 100.0 | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 100.0 / 100.0 |

## Controls (seed-mean success %, native site)

|                     |   class_mean_delta_oracle_native |   full_patch |   identity |   mean_delta_native |   random_normmatched |   shuffled_target_native |
|:--------------------|---------------------------------:|-------------:|-----------:|--------------------:|---------------------:|-------------------------:|
| ('weekday', 'L12')  |                            100   |        100   |          0 |                   0 |                  0   |                      0   |
| ('weekday', 'post') |                             99.6 |         99.6 |          0 |                   0 |                  0.1 |                      0.1 |

## Geometry of the edits (seed-mean; rank N−1)

|                                      |   delta_cos |   rel_err |   state_cos |   update_norm_ratio |
|:-------------------------------------|------------:|----------:|------------:|--------------------:|
| ('weekday', 'L12', 'editor_direct')  |       0.821 |     0.564 |       0.968 |               0.831 |
| ('weekday', 'L12', 'editor_native')  |       0.867 |     0.49  |       0.975 |               0.865 |
| ('weekday', 'post', 'editor_direct') |       0.61  |     0.797 |       0.968 |               0.696 |
| ('weekday', 'post', 'editor_native') |       0.686 |     0.725 |       0.973 |               0.695 |

## Rank sweep (seed-mean success %, post-norm group)


### weekday

| kind   |   0 |   2 |    4 |    5 |    6 |    8 |   11 |   16 |   32 |
|:-------|----:|----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| direct |   0 |  28 | 69   | 81.9 | 87.4 | 89.2 | 89.1 | 88.9 | 89.2 |
| native |   0 |  33 | 78.1 | 92.3 | 97.1 | 97.5 | 97.6 | 97.6 | 97.8 |
