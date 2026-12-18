# Native calibration audit (Stage 16, explore)

Native editor = v1 in-format ridge-RRR editor (rank N−1) of the target loop applied to the target state.

| domain | site | target loop | N0 native | N1 × val-scalar (α) | N2 × κ (norm ratio) | N2ls × κ_ls | κ | κ_ls |
|---|---|---|---|---|---|---|---|---|
| weekday | post | 1 | 97.4 | 97.4 (1.0) | 97.1 | 97.1 | 1.123 | 0.986 |
| weekday | post | 2 | 97.6 | 97.6 (1.0) | 97.4 | 97.6 | 1.196 | 0.994 |
| weekday | post | 3 | 93.8 | 94.5 (1.5) | 95.5 | 93.6 | 1.253 | 0.990 |
| weekday | L12 | 1 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.150 | 0.992 |
| weekday | L12 | 2 | 94.3 | 98.3 (1.5) | 97.6 | 93.1 | 1.177 | 0.972 |
| weekday | L12 | 3 | 88.8 | 96.4 (1.5) | 94.8 | 88.6 | 1.237 | 0.994 |
| month | post | 1 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.105 | 1.000 |
| month | post | 2 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.136 | 0.997 |
| month | post | 3 | 97.2 | 97.9 (1.25) | 97.8 | 97.2 | 1.209 | 0.994 |
| month | L12 | 1 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.117 | 0.985 |
| month | L12 | 2 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.163 | 0.998 |
| month | L12 | 3 | 98.9 | 99.7 (1.25) | 99.7 | 98.8 | 1.200 | 0.995 |
| symbol | post | 1 | 99.6 | 99.6 (1.0) | 99.6 | 99.6 | 1.046 | 0.998 |
| symbol | post | 2 | 99.4 | 99.4 (1.0) | 99.7 | 99.4 | 1.135 | 0.996 |
| symbol | post | 3 | 95.8 | 95.8 (1.0) | 96.1 | 96.0 | 1.145 | 0.998 |
| symbol | L12 | 1 | 99.6 | 99.6 (1.0) | 99.6 | 99.6 | 1.064 | 0.995 |
| symbol | L12 | 2 | 99.6 | 99.6 (1.0) | 99.6 | 99.6 | 1.115 | 0.998 |
| symbol | L12 | 3 | 97.5 | 97.5 (1.0) | 97.9 | 97.6 | 1.139 | 0.995 |

κ = cross-fitted (5 world folds of the editor-train worlds) median ‖d‖/‖δ̂‖; κ_ls = cross-fitted least-squares slope Σ⟨δ̂,d⟩/Σ‖δ̂‖². N1 uses the v2 validation scalar (the same 48 validation worlds and the same α grid as C12p). N2/N2ls use only the training labels the native editor was already fitted on.
