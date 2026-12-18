# Loop-1 specialisation (Stage 10, exploratory)

Same input and token at every unrolled position; per-layer statistics in `layerwise_dynamics.csv`. `loop1_gap` = mean similarity among loop pairs (2,3),(2,4),(3,4) − mean similarity of the pairs involving loop 1 (for angles the sign is reversed: positive = loop 1 more different). Block updates and the loop-boundary RMSNorm are separate.

## Same-layer update cosine (centred)

| corpus | layers 1–3 gap | layers 4–12 gap | layers 13–24 gap | layer of max gap | adj. pairs at layer 12: 1–2 / 2–3 / 3–4 | step ratio (2–3 − 1–2)/(3–4 − 2–3), median over layers 4–24 |
|---|---|---|---|---|---|---|
| WikiText | 0.70 | 0.32 | 0.25 | 1 | 0.57 / 0.76 / 0.88 | 1.6 |
| weekday P1 | 0.71 | 0.34 | 0.26 | 1 | 0.55 / 0.79 / 0.91 | 2.2 |
| weekday P2 | 0.44 | 0.32 | 0.30 | 1 | 0.31 / 0.52 / 0.68 | 1.1 |
| month P1 | 0.75 | 0.32 | 0.23 | 1 | 0.60 / 0.81 / 0.92 | 2.1 |
| month P2 | 0.51 | 0.37 | 0.30 | 1 | 0.32 / 0.59 / 0.73 | 1.6 |
| symbol P1 | 0.72 | 0.28 | 0.15 | 1 | 0.66 / 0.81 / 0.91 | 1.3 |
| symbol P2 | 0.54 | 0.39 | 0.31 | 1 | 0.34 / 0.59 / 0.76 | 1.2 |

## Same-layer update cosine (unit-norm updates, centred)

| corpus | layers 1–3 gap | layers 4–12 gap | layers 13–24 gap | layer of max gap | adj. pairs at layer 12: 1–2 / 2–3 / 3–4 | step ratio (2–3 − 1–2)/(3–4 − 2–3), median over layers 4–24 |
|---|---|---|---|---|---|---|
| WikiText | 0.71 | 0.32 | 0.25 | 1 | 0.57 / 0.76 / 0.88 | 1.6 |
| weekday P1 | 0.72 | 0.34 | 0.26 | 1 | 0.55 / 0.79 / 0.91 | 2.1 |
| weekday P2 | 0.46 | 0.32 | 0.30 | 1 | 0.31 / 0.52 / 0.68 | 1.1 |
| month P1 | 0.75 | 0.32 | 0.23 | 1 | 0.60 / 0.81 / 0.92 | 2.1 |
| month P2 | 0.53 | 0.37 | 0.30 | 1 | 0.32 / 0.59 / 0.73 | 1.6 |
| symbol P1 | 0.72 | 0.28 | 0.14 | 1 | 0.66 / 0.81 / 0.91 | 1.3 |
| symbol P2 | 0.56 | 0.39 | 0.32 | 1 | 0.34 / 0.59 / 0.76 | 1.2 |

## Same-layer state cosine (centred)

| corpus | layers 1–3 gap | layers 4–12 gap | layers 13–24 gap | layer of max gap | adj. pairs at layer 12: 1–2 / 2–3 / 3–4 | step ratio (2–3 − 1–2)/(3–4 − 2–3), median over layers 4–24 |
|---|---|---|---|---|---|---|
| WikiText | 0.51 | 0.24 | 0.19 | 0 | 0.72 / 0.86 / 0.93 | 1.9 |
| weekday P1 | 0.58 | 0.27 | 0.21 | 0 | 0.66 / 0.85 / 0.94 | 2.3 |
| weekday P2 | 0.37 | 0.33 | 0.30 | 0 | 0.34 / 0.57 / 0.73 | 1.4 |
| month P1 | 0.56 | 0.24 | 0.18 | 0 | 0.71 / 0.87 / 0.95 | 2.1 |
| month P2 | 0.43 | 0.39 | 0.30 | 0 | 0.35 / 0.63 / 0.77 | 1.9 |
| symbol P1 | 0.49 | 0.18 | 0.10 | 0 | 0.79 / 0.90 / 0.95 | 1.7 |
| symbol P2 | 0.45 | 0.39 | 0.30 | 0 | 0.37 / 0.64 / 0.80 | 1.5 |

## Same-layer state cosine (RMS-normalised, centred)

| corpus | layers 1–3 gap | layers 4–12 gap | layers 13–24 gap | layer of max gap | adj. pairs at layer 12: 1–2 / 2–3 / 3–4 | step ratio (2–3 − 1–2)/(3–4 − 2–3), median over layers 4–24 |
|---|---|---|---|---|---|---|
| WikiText | 0.50 | 0.23 | 0.19 | 0 | 0.72 / 0.86 / 0.93 | 1.8 |
| weekday P1 | 0.58 | 0.27 | 0.20 | 0 | 0.66 / 0.85 / 0.94 | 2.2 |
| weekday P2 | 0.38 | 0.33 | 0.30 | 0 | 0.34 / 0.56 / 0.73 | 1.4 |
| month P1 | 0.57 | 0.24 | 0.18 | 0 | 0.71 / 0.87 / 0.95 | 2.1 |
| month P2 | 0.44 | 0.39 | 0.30 | 0 | 0.35 / 0.63 / 0.77 | 1.9 |
| symbol P1 | 0.50 | 0.18 | 0.10 | 0 | 0.79 / 0.90 / 0.95 | 1.7 |
| symbol P2 | 0.46 | 0.39 | 0.30 | 0 | 0.37 / 0.64 / 0.80 | 1.5 |

## Boundary (loop-final RMSNorm) and norms

| corpus | loop | ‖h‖ loop input | ‖h‖ layer 24 (pre-norm) | ‖h‖ post-norm | cos(pre, post) | cos(pre, post) centred |
|---|---|---|---|---|---|---|
| WikiText | 1 | 1.0 | 34.2 | 23.7 | 0.632 | 0.778 |
| WikiText | 2 | 23.7 | 26.4 | 36.5 | 0.751 | 0.829 |
| WikiText | 3 | 36.5 | 23.7 | 43.2 | 0.827 | 0.923 |
| WikiText | 4 | 43.2 | 23.6 | 44.7 | 0.845 | 0.938 |
| weekday P1 | 1 | 1.1 | 28.3 | 27.2 | 0.628 | 0.800 |
| weekday P1 | 2 | 27.2 | 23.8 | 40.6 | 0.809 | 0.945 |
| weekday P1 | 3 | 40.6 | 24.1 | 42.6 | 0.829 | 0.961 |
| weekday P1 | 4 | 42.6 | 24.9 | 42.9 | 0.830 | 0.958 |
| weekday P2 | 1 | 0.6 | 37.7 | 17.2 | 0.551 | 0.791 |
| weekday P2 | 2 | 17.2 | 31.3 | 28.3 | 0.618 | 0.708 |
| weekday P2 | 3 | 28.3 | 23.5 | 43.7 | 0.792 | 0.954 |
| weekday P2 | 4 | 43.7 | 24.0 | 45.2 | 0.806 | 0.965 |
| month P1 | 1 | 1.0 | 23.3 | 36.3 | 0.752 | 0.832 |
| month P1 | 2 | 36.3 | 23.3 | 40.7 | 0.807 | 0.952 |
| month P1 | 3 | 40.7 | 24.0 | 41.4 | 0.807 | 0.959 |
| month P1 | 4 | 41.4 | 24.4 | 41.7 | 0.809 | 0.959 |
| month P2 | 1 | 0.6 | 35.7 | 19.5 | 0.558 | 0.745 |
| month P2 | 2 | 19.5 | 30.1 | 31.5 | 0.647 | 0.707 |
| month P2 | 3 | 31.5 | 24.2 | 44.1 | 0.790 | 0.949 |
| month P2 | 4 | 44.1 | 24.5 | 45.8 | 0.808 | 0.955 |
| symbol P1 | 1 | 1.1 | 34.0 | 18.7 | 0.576 | 0.920 |
| symbol P1 | 2 | 18.7 | 29.2 | 29.1 | 0.648 | 0.848 |
| symbol P1 | 3 | 29.1 | 22.1 | 44.5 | 0.828 | 0.944 |
| symbol P1 | 4 | 44.5 | 23.4 | 45.3 | 0.837 | 0.950 |
| symbol P2 | 1 | 0.6 | 37.0 | 17.7 | 0.548 | 0.787 |
| symbol P2 | 2 | 17.7 | 28.2 | 33.8 | 0.673 | 0.745 |
| symbol P2 | 3 | 33.8 | 25.0 | 43.2 | 0.779 | 0.953 |
| symbol P2 | 4 | 43.2 | 25.6 | 43.8 | 0.780 | 0.960 |

## Early-layer norm reset in loops 2–4

Loops 2–4 receive the post-norm state (‖h‖ ≈ 17–45) and their first four layers shrink it 4–8× while keeping its direction largely (cos(h_in, h_out) per layer 0.6–0.9): by layer 4 all loops sit at a similar scale (‖h‖ ≈ 2–9). Loop 1 starts from the embedding (‖h‖ ≈ 1) and only grows. The early-layer loop-1 dissimilarity is therefore largely a different starting point and an opposite-sign norm trajectory, not a different computation established by the same layers.

| corpus | loop | ‖h‖ layer 0 | ‖h‖ layer 4 | ratio | cos(h_in, h_out), layers 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| WikiText | 1 | 1.0 | 3.0 | 3.09 | 0.77 / 0.63 / 0.69 / 0.71 |
| WikiText | 2 | 23.7 | 4.8 | 0.20 | 0.71 / 0.76 / 0.82 / 0.86 |
| WikiText | 3 | 36.5 | 6.0 | 0.17 | 0.70 / 0.79 / 0.85 / 0.89 |
| WikiText | 4 | 43.2 | 6.7 | 0.16 | 0.68 / 0.80 / 0.87 / 0.91 |
| weekday P1 | 1 | 1.1 | 3.2 | 2.90 | 0.87 / 0.69 / 0.74 / 0.67 |
| weekday P1 | 2 | 27.2 | 5.6 | 0.20 | 0.69 / 0.77 / 0.83 / 0.83 |
| weekday P1 | 3 | 40.6 | 6.8 | 0.17 | 0.69 / 0.79 / 0.85 / 0.86 |
| weekday P1 | 4 | 42.6 | 7.4 | 0.17 | 0.67 / 0.80 / 0.86 / 0.88 |
| weekday P2 | 1 | 0.6 | 1.8 | 3.00 | 0.44 / 0.56 / 0.69 / 0.72 |
| weekday P2 | 2 | 17.2 | 3.3 | 0.19 | 0.71 / 0.73 / 0.82 / 0.85 |
| weekday P2 | 3 | 28.3 | 4.2 | 0.15 | 0.68 / 0.75 / 0.83 / 0.87 |
| weekday P2 | 4 | 43.7 | 5.3 | 0.12 | 0.64 / 0.76 / 0.84 / 0.90 |
| month P1 | 1 | 1.0 | 3.0 | 2.94 | 0.81 / 0.70 / 0.76 / 0.73 |
| month P1 | 2 | 36.3 | 5.6 | 0.15 | 0.70 / 0.77 / 0.83 / 0.86 |
| month P1 | 3 | 40.7 | 6.7 | 0.16 | 0.68 / 0.80 / 0.86 / 0.89 |
| month P1 | 4 | 41.4 | 7.3 | 0.18 | 0.65 / 0.81 / 0.87 / 0.91 |
| month P2 | 1 | 0.6 | 1.9 | 3.05 | 0.44 / 0.55 / 0.69 / 0.73 |
| month P2 | 2 | 19.5 | 3.4 | 0.17 | 0.70 / 0.72 / 0.82 / 0.86 |
| month P2 | 3 | 31.5 | 4.3 | 0.14 | 0.66 / 0.75 / 0.83 / 0.87 |
| month P2 | 4 | 44.1 | 5.3 | 0.12 | 0.63 / 0.77 / 0.85 / 0.90 |
| symbol P1 | 1 | 1.1 | 3.1 | 2.84 | 0.92 / 0.76 / 0.77 / 0.71 |
| symbol P1 | 2 | 18.7 | 5.6 | 0.30 | 0.72 / 0.78 / 0.84 / 0.88 |
| symbol P1 | 3 | 29.1 | 7.0 | 0.24 | 0.70 / 0.79 / 0.86 / 0.90 |
| symbol P1 | 4 | 44.5 | 8.7 | 0.20 | 0.66 / 0.82 / 0.88 / 0.92 |
| symbol P2 | 1 | 0.6 | 1.9 | 3.02 | 0.44 / 0.59 / 0.67 / 0.72 |
| symbol P2 | 2 | 17.7 | 3.2 | 0.18 | 0.70 / 0.73 / 0.82 / 0.85 |
| symbol P2 | 3 | 33.8 | 4.4 | 0.13 | 0.63 / 0.75 / 0.83 / 0.88 |
| symbol P2 | 4 | 43.2 | 5.3 | 0.12 | 0.59 / 0.77 / 0.85 / 0.90 |

## Effective rank (entropy of centred singular-value spectrum) and top-1 energy

| corpus | loop | state eff. rank, layers 0 / 1 / 3 / 12 / 24 | RMS-normalised state eff. rank 0 / 1 / 12 | unit-update eff. rank 1 / 3 / 12 / 24 | state top-1 energy, layers 1 / 12 |
|---|---|---|---|---|---|
| WikiText | 1 | 471 / 4 / 3 / 32 / 44 | 361 / 453 / 654 | 225 / 743 / 844 / 9 | 0.84 / 0.58 |
| WikiText | 2 | 507 / 730 / 693 / 702 / 130 | 632 / 735 / 685 | 544 / 842 / 882 / 40 | 0.04 / 0.03 |
| WikiText | 3 | 544 / 772 / 673 / 660 / 403 | 572 / 753 / 646 | 446 / 842 / 865 / 188 | 0.03 / 0.03 |
| WikiText | 4 | 525 / 762 / 634 / 610 / 460 | 510 / 734 / 596 | 370 / 813 / 826 / 262 | 0.02 / 0.03 |
| weekday P1 | 1 | 6 / 9 / 31 / 39 / 14 | 6 / 10 / 39 | 23 / 39 / 53 / 3 | 0.21 / 0.16 |
| weekday P1 | 2 | 35 / 43 / 41 / 43 / 48 | 45 / 47 / 43 | 47 / 51 / 59 / 30 | 0.17 / 0.15 |
| weekday P1 | 3 | 49 / 49 / 43 / 42 / 47 | 50 / 50 / 43 | 51 / 53 / 58 / 45 | 0.14 / 0.15 |
| weekday P1 | 4 | 46 / 47 / 39 / 37 / 43 | 47 / 47 / 37 | 47 / 48 / 50 / 42 | 0.15 / 0.16 |
| weekday P2 | 1 | 1 / 30 / 28 / 36 / 9 | 1 / 31 / 36 | 31 / 40 / 43 / 2 | 0.11 / 0.18 |
| weekday P2 | 2 | 27 / 44 / 37 / 40 / 6 | 40 / 47 / 40 | 40 / 50 / 49 / 2 | 0.17 / 0.19 |
| weekday P2 | 3 | 21 / 41 / 33 / 37 / 36 | 33 / 44 / 39 | 32 / 46 / 49 / 43 | 0.24 / 0.25 |
| weekday P2 | 4 | 37 / 38 / 26 / 28 / 37 | 38 / 40 / 29 | 38 / 39 / 39 / 58 | 0.26 / 0.31 |
| month P1 | 1 | 11 / 16 / 46 / 44 / 18 | 11 / 16 / 44 | 35 / 56 / 56 / 6 | 0.12 / 0.15 |
| month P1 | 2 | 43 / 47 / 49 / 49 / 52 | 47 / 49 / 50 | 49 / 58 / 64 / 32 | 0.17 / 0.14 |
| month P1 | 3 | 54 / 55 / 53 / 48 / 51 | 55 / 55 / 48 | 56 / 64 / 62 / 43 | 0.14 / 0.13 |
| month P1 | 4 | 51 / 51 / 48 / 43 / 48 | 51 / 51 / 44 | 51 / 59 / 56 / 43 | 0.15 / 0.14 |
| month P2 | 1 | 1 / 30 / 26 / 32 / 5 | 1 / 30 / 32 | 30 / 34 / 37 / 2 | 0.12 / 0.18 |
| month P2 | 2 | 15 / 34 / 28 / 29 / 6 | 31 / 38 / 29 | 30 / 39 / 36 / 3 | 0.21 / 0.25 |
| month P2 | 3 | 18 / 33 / 25 / 29 / 28 | 24 / 35 / 30 | 23 / 37 / 38 / 29 | 0.26 / 0.29 |
| month P2 | 4 | 29 / 31 / 21 / 23 / 29 | 29 / 32 / 25 | 28 / 33 / 33 / 46 | 0.30 / 0.34 |
| symbol P1 | 1 | 11 / 12 / 21 / 32 / 62 | 11 / 13 / 32 | 31 / 29 / 61 / 44 | 0.11 / 0.11 |
| symbol P1 | 2 | 80 / 80 / 56 / 52 / 41 | 80 / 81 / 53 | 99 / 84 / 103 / 7 | 0.08 / 0.09 |
| symbol P1 | 3 | 89 / 99 / 62 / 51 / 71 | 108 / 105 / 52 | 125 / 98 / 97 / 64 | 0.07 / 0.09 |
| symbol P1 | 4 | 82 / 78 / 48 / 42 / 63 | 83 / 78 / 43 | 88 / 70 / 77 / 80 | 0.08 / 0.10 |
| symbol P2 | 1 | 1 / 31 / 28 / 35 / 9 | 1 / 31 / 35 | 31 / 36 / 42 / 2 | 0.15 / 0.19 |
| symbol P2 | 2 | 26 / 44 / 36 / 39 / 8 | 39 / 46 / 39 | 38 / 50 / 51 / 4 | 0.19 / 0.21 |
| symbol P2 | 3 | 30 / 50 / 36 / 40 / 38 | 37 / 51 / 41 | 34 / 53 / 52 / 43 | 0.21 / 0.24 |
| symbol P2 | 4 | 41 / 41 / 26 / 28 / 39 | 42 / 45 / 29 | 41 / 44 / 39 / 59 | 0.28 / 0.31 |

## Semantic subspaces (mean principal angle, degrees; Stage-1 sentences)

| corpus | metric | layer 0 (loop input): 1–2 / 2–3 / 3–4 | layer 12: 1–2 / 2–3 / 3–4 | layer 24: 1–2 / 2–3 / 3–4 |
|---|---|---|---|---|
| weekday P1 | class_center_angle | 79 / 26 / 11 | 22 / 9 / 5 | 26 / 10 / 6 |
| weekday P1 | cf_delta_angle | 81 / 35 / 13 | 22 / 10 / 6 | 26 / 18 / 6 |
| weekday P2 | class_center_angle | 87 / 56 / 43 | 68 / 51 / 38 | 55 / 48 / 19 |
| weekday P2 | cf_delta_angle | 88 / 52 / 44 | 61 / 45 / 38 | 46 / 34 / 45 |
| month P1 | class_center_angle | 77 / 18 / 8 | 19 / 7 / 4 | 17 / 7 / 4 |
| month P1 | cf_delta_angle | 78 / 22 / 9 | 19 / 8 / 5 | 23 / 8 / 5 |
| month P2 | class_center_angle | 86 / 55 / 37 | 65 / 47 / 41 | 54 / 40 / 21 |
| month P2 | cf_delta_angle | 86 / 54 / 53 | 63 / 50 / 44 | 48 / 44 / 48 |
| symbol P1 | class_center_angle | 77 / 19 / 16 | 23 / 11 / 7 | 20 / 17 / 7 |
| symbol P1 | cf_delta_angle | 78 / 27 / 19 | 30 / 16 / 11 | 22 / 16 / 14 |
| symbol P2 | class_center_angle | 86 / 48 / 18 | 65 / 47 / 34 | 50 / 20 / 9 |
| symbol P2 | cf_delta_angle | 87 / 44 / 23 | 63 / 44 / 36 | 45 / 27 / 13 |

