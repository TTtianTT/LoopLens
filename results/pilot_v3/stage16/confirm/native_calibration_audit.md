# Native calibration audit (Stage 16, confirm)

Native editor = v1 in-format ridge-RRR editor (rank N−1) of the target loop applied to the target state.

| domain | site | target loop | N0 native | N1 × val-scalar (α) | N2 × κ (norm ratio) | N2ls × κ_ls | κ | κ_ls |
|---|---|---|---|---|---|---|---|---|
| weekday | post | 1 | 97.3 | 97.3 (1.0) | 97.0 | 97.4 | 1.123 | 0.986 |
| weekday | post | 2 | 99.0 | 99.0 (1.0) | 98.7 | 99.0 | 1.196 | 0.994 |
| weekday | post | 3 | 94.5 | 96.5 (1.5) | 96.8 | 94.5 | 1.253 | 0.990 |
| weekday | L12 | 1 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.150 | 0.992 |
| weekday | L12 | 2 | 94.6 | 97.8 (1.5) | 97.1 | 93.7 | 1.177 | 0.972 |
| weekday | L12 | 3 | 88.9 | 95.9 (1.5) | 94.6 | 88.7 | 1.237 | 0.994 |
| month | post | 1 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.105 | 1.000 |
| month | post | 2 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.136 | 0.997 |
| month | post | 3 | 96.9 | 98.1 (1.25) | 98.2 | 96.9 | 1.209 | 0.994 |
| month | L12 | 1 | 100.0 | 100.0 (1.0) | 100.0 | 100.0 | 1.117 | 0.985 |
| month | L12 | 2 | 99.9 | 99.9 (1.0) | 100.0 | 99.9 | 1.163 | 0.998 |
| month | L12 | 3 | 98.8 | 99.4 (1.25) | 99.4 | 98.7 | 1.200 | 0.995 |
| symbol | post | 1 | 99.9 | 99.9 (1.0) | 99.9 | 99.9 | 1.046 | 0.998 |
| symbol | post | 2 | 99.9 | 99.9 (1.0) | 99.9 | 99.9 | 1.135 | 0.996 |
| symbol | post | 3 | 96.3 | 96.3 (1.0) | 96.3 | 96.4 | 1.145 | 0.998 |
| symbol | L12 | 1 | 99.9 | 99.9 (1.0) | 99.9 | 99.9 | 1.064 | 0.995 |
| symbol | L12 | 2 | 99.9 | 99.9 (1.0) | 99.9 | 99.9 | 1.115 | 0.998 |
| symbol | L12 | 3 | 98.3 | 98.3 (1.0) | 98.8 | 98.3 | 1.139 | 0.995 |

κ = cross-fitted (5 world folds of the editor-train worlds) median ‖d‖/‖δ̂‖; κ_ls = cross-fitted least-squares slope Σ⟨δ̂,d⟩/Σ‖δ̂‖². N1 uses the v2 validation scalar (the same 48 validation worlds and the same α grid as C12p). N2/N2ls use only the training labels the native editor was already fitted on.
