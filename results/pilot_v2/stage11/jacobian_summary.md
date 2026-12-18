# Stage 11 — Jacobian and actual causal response (exploratory, mechanism diagnostic only)

m(h) = logit(target code) − logit(source code) at the answer position; g_j = ∂m/∂h_j at the target loop's post-norm query state, by autograd through the real remaining computation (FP32 copy, frozen parameters). Gradients and test labels are diagnostics only, never a method.

## Checks

| domain | check | value |
|---|---|---|
| weekday | identity_insertion_loop1_max_abs_margin_diff | 0 |
| weekday | identity_insertion_loop3_max_abs_margin_diff | 0 |
| weekday | grad_finite_loop1 | 1 |
| weekday | grad_vs_forward_margin_maxdiff_loop1 | 0 |
| weekday | grad_finite_loop3 | 1 |
| weekday | grad_vs_forward_margin_maxdiff_loop3 | 0 |
| weekday | finite_diff_tgt_oracle_eps0.05_corr | 1 |
| weekday | finite_diff_tgt_oracle_eps0.05_median_rel_err | 0.004069 |
| weekday | finite_diff_tgt_oracle_eps0.5_corr | 1 |
| weekday | finite_diff_tgt_oracle_eps0.5_median_rel_err | 0.007537 |
| weekday | finite_diff_tgt_oracle_eps2.0_corr | 0.9962 |
| weekday | finite_diff_tgt_oracle_eps2.0_median_rel_err | 0.1432 |
| weekday | finite_diff_native_eps0.05_corr | 1 |
| weekday | finite_diff_native_eps0.05_median_rel_err | 0.006928 |
| weekday | finite_diff_native_eps0.5_corr | 1 |
| weekday | finite_diff_native_eps0.5_median_rel_err | 0.003688 |
| weekday | finite_diff_native_eps2.0_corr | 0.9883 |
| weekday | finite_diff_native_eps2.0_median_rel_err | 0.1131 |
| weekday | finite_diff_random_nm_eps0.05_corr | 0.9999 |
| weekday | finite_diff_random_nm_eps0.05_median_rel_err | 0.01272 |
| weekday | finite_diff_random_nm_eps0.5_corr | 1 |
| weekday | finite_diff_random_nm_eps0.5_median_rel_err | 0.001541 |
| weekday | finite_diff_random_nm_eps2.0_corr | 0.9998 |
| weekday | finite_diff_random_nm_eps2.0_median_rel_err | 0.01572 |
| weekday | bf16_vs_fp32_grad_cos_mean | 0.9992 |
| weekday | bf16_vs_fp32_grad_cos_min | 0.998 |
| weekday | bf16_vs_fp32_margin_max_abs_diff | 0.1159 |
| weekday | bf16_vs_fp32_gradnorm_ratio_median | 1 |
| month | identity_insertion_loop1_max_abs_margin_diff | 0 |
| month | identity_insertion_loop3_max_abs_margin_diff | 0 |
| month | grad_finite_loop1 | 1 |
| month | grad_vs_forward_margin_maxdiff_loop1 | 0 |
| month | grad_finite_loop3 | 1 |
| month | grad_vs_forward_margin_maxdiff_loop3 | 0 |
| month | finite_diff_tgt_oracle_eps0.05_corr | 1 |
| month | finite_diff_tgt_oracle_eps0.05_median_rel_err | 0.003966 |
| month | finite_diff_tgt_oracle_eps0.5_corr | 1 |
| month | finite_diff_tgt_oracle_eps0.5_median_rel_err | 0.005406 |
| month | finite_diff_tgt_oracle_eps2.0_corr | 0.9989 |
| month | finite_diff_tgt_oracle_eps2.0_median_rel_err | 0.09869 |
| month | finite_diff_native_eps0.05_corr | 1 |
| month | finite_diff_native_eps0.05_median_rel_err | 0.005938 |
| month | finite_diff_native_eps0.5_corr | 1 |
| month | finite_diff_native_eps0.5_median_rel_err | 0.006969 |
| month | finite_diff_native_eps2.0_corr | 0.9986 |
| month | finite_diff_native_eps2.0_median_rel_err | 0.1271 |
| month | finite_diff_random_nm_eps0.05_corr | 1 |
| month | finite_diff_random_nm_eps0.05_median_rel_err | 0.007114 |
| month | finite_diff_random_nm_eps0.5_corr | 1 |
| month | finite_diff_random_nm_eps0.5_median_rel_err | 0.0007627 |
| month | finite_diff_random_nm_eps2.0_corr | 0.9999 |
| month | finite_diff_random_nm_eps2.0_median_rel_err | 0.01127 |

## α = 1: gradient alignment and first-order accuracy (per delta type, mean over pairs L1→L3, L3→L1, L2→L3)

| domain | delta | success | ‖g‖ | ‖δ‖ | g·δ | cos(g,δ) | actual Δm | predicted Δm | Pearson | Spearman | sign acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| month | direct | 69.3% | 1.04 | 12.2 | 0.17 | 0.012 | 6.63 | 0.17 | -0.07 | -0.08 | 0.71 |
| month | native | 98.2% | 1.04 | 10.2 | 0.21 | 0.019 | 8.66 | 0.21 | -0.28 | -0.28 | 0.79 |
| month | random_nm | 0.1% | 1.04 | 12.2 | -0.01 | -0.001 | 0.30 | -0.01 | 0.41 | 0.56 | 0.71 |
| month | src_oracle | 91.9% | 1.04 | 11.4 | 0.23 | 0.019 | 8.14 | 0.23 | -0.21 | -0.20 | 0.80 |
| month | src_oracle_nm | 99.3% | 1.04 | 12.2 | 0.24 | 0.019 | 8.77 | 0.24 | -0.25 | -0.24 | 0.80 |
| month | src_pred | 83.0% | 1.04 | 9.7 | 0.20 | 0.019 | 7.52 | 0.20 | -0.19 | -0.20 | 0.78 |
| month | tgt_oracle | 99.8% | 1.04 | 12.2 | 0.25 | 0.019 | 8.92 | 0.25 | -0.29 | -0.27 | 0.80 |
| weekday | direct | 50.8% | 1.03 | 11.8 | 0.04 | 0.002 | 5.71 | 0.04 | -0.06 | -0.05 | 0.57 |
| weekday | native | 95.6% | 1.03 | 8.0 | 0.20 | 0.022 | 8.89 | 0.20 | -0.34 | -0.37 | 0.75 |
| weekday | random_nm | 0.0% | 1.03 | 9.9 | -0.00 | -0.000 | 0.18 | -0.00 | 0.50 | 0.63 | 0.75 |
| weekday | src_oracle | 90.9% | 1.03 | 9.5 | 0.25 | 0.025 | 8.53 | 0.25 | -0.36 | -0.38 | 0.78 |
| weekday | src_oracle_nm | 99.5% | 1.03 | 9.9 | 0.26 | 0.025 | 9.25 | 0.26 | -0.43 | -0.43 | 0.78 |
| weekday | src_pred | 76.2% | 1.03 | 7.8 | 0.19 | 0.023 | 7.48 | 0.19 | -0.27 | -0.29 | 0.75 |
| weekday | tgt_oracle | 99.8% | 1.03 | 9.9 | 0.25 | 0.023 | 9.34 | 0.25 | -0.43 | -0.43 | 0.79 |

## First-order accuracy vs α (pooled over pairs and delta types)

| domain | α | Pearson (pred, actual) | sign accuracy | median actual / predicted |
|---|---|---|---|---|
| month | 0.25 | 0.85 | 0.89 | 1.43 |
| month | 0.5 | 0.27 | 0.80 | 6.62 |
| month | 0.75 | -0.02 | 0.78 | 23.60 |
| month | 1.0 | -0.13 | 0.77 | 19.91 |
| month | 1.5 | -0.19 | 0.75 | 14.81 |
| month | 2.0 | -0.20 | 0.74 | 10.96 |
| weekday | 0.25 | 0.82 | 0.90 | 1.38 |
| weekday | 0.5 | 0.20 | 0.79 | 4.18 |
| weekday | 0.75 | -0.09 | 0.75 | 20.90 |
| weekday | 1.0 | -0.20 | 0.74 | 19.84 |
| weekday | 1.5 | -0.29 | 0.71 | 13.95 |
| weekday | 2.0 | -0.31 | 0.71 | 10.53 |

## Integrated gradients (worlds 0–15, α = 1, 8 midpoints) vs first order

| domain | delta | n | Pearson IG | Pearson first-order | median actual/IG | median actual/first-order |
|---|---|---|---|---|---|---|
| month | direct | 576 | 0.58 | -0.10 | 1.00 | 14.25 |
| month | native | 576 | 0.24 | -0.31 | 1.00 | 30.60 |
| month | random_nm | 576 | 1.00 | 0.43 | 1.00 | 0.74 |
| month | src_oracle | 576 | 0.21 | -0.08 | 1.00 | 25.54 |
| month | src_oracle_nm | 576 | 0.23 | -0.25 | 1.03 | 27.38 |
| month | src_pred | 576 | 0.27 | -0.03 | 1.01 | 24.17 |
| month | tgt_oracle | 576 | 0.22 | -0.30 | 1.05 | 26.38 |
| weekday | direct | 336 | 0.57 | 0.04 | 1.00 | 1.32 |
| weekday | native | 336 | 0.25 | -0.39 | 1.02 | 22.19 |
| weekday | random_nm | 336 | 1.00 | 0.52 | 1.00 | 0.94 |
| weekday | src_oracle | 336 | 0.11 | -0.22 | 1.00 | 16.50 |
| weekday | src_oracle_nm | 336 | 0.27 | -0.49 | 1.02 | 19.17 |
| weekday | src_pred | 336 | 0.34 | -0.13 | 1.01 | 14.62 |
| weekday | tgt_oracle | 336 | 0.17 | -0.47 | 1.04 | 24.11 |

## Does alignment with g explain success beyond ‖δ‖? (α = 1, all non-random deltas and pairs pooled)

| domain | n | R² success ~ log‖δ‖ | + cos(g,δ) | R² success ~ g·δ | partial Spearman(success, cos ∣ log‖δ‖) | partial Spearman(Δm, cos ∣ log‖δ‖) |
|---|---|---|---|---|---|---|
| month | 20736 | 0.014 | 0.020 | 0.005 | 0.05 | -0.11 |
| weekday | 12096 | 0.002 | 0.026 | 0.024 | 0.09 | -0.19 |

