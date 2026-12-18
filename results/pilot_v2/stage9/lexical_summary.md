# Stage 9 — lexical controls (weekday, month)

## weekday: calibration (100 calibration worlds; rules fixed in PILOT_V2_PLAN.md)

| task | prompt | clean acc. | eligible | best neutral position (it2_post oracle patch) | qualifies (≥ 0.5)? |
|---|---|---|---|---|---|
| A | Codebook … The selected day/month is X. Its code is | 100.0% | 100.0% | n1 (0.0%) | False |
| B | Codebook … Today is X. The code for {tomorrow, yesterday, the day after tomorrow} is (3 phrasings) | 6.3% | 0.1% | last (34.7%) | False |
| C | (no codebook) [lead-in] Today is X. {Tomorrow, Yesterday, The day after tomorrow} is (3 phrasings) | 77.0% | 68.9% | last (5.9%) | False |

Task B degradation (forward ops +1/+2 only; table = both answers + random others, never the mentioned class):

* 4-way: clean acc. source 27.3%, counterfactual 18.6%, eligible 1.7% (chance 25.0%)
* 2-way: clean acc. source 50.7%, counterfactual 50.2%, eligible 11.0% (chance 50.0%)
* decision: INCONCLUSIVE: clean accuracy < 0.6 even at 2-way → Task B **INCONCLUSIVE**; fallback Task C (no codebook) added as a logged deviation.

Oracle single-position patch success, weekday task C, calibration worlds 0–39 (`calib_patch_C_weekday.csv`; suffix_all = all tokens after X):

| position | it1_L12 | it1_post | it2_L12 | it2_post | it3_L12 | it3_post |
|---|---|---|---|---|---|---|
| X | 77.2 | 76.7 | 77.1 | 76.6 | 77.4 | 73.7 |
| last | 5.6 | 6.0 | 5.8 | 5.9 | 5.8 | 8.3 |
| n1 | 5.3 | 5.5 | 5.4 | 5.4 | 5.4 | 5.2 |

Oracle single-position patch success, weekday task A, calibration worlds 0–39 (`calib_patch_weekday.csv`; suffix_all = all tokens after X):

| position | it1_L12 | it1_post | it2_L12 | it2_post | it3_L12 | it3_post |
|---|---|---|---|---|---|---|
| X | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 98.6 |
| last | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 |
| n1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| n2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| n3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| suffix_all | – | 0.0 | – | 0.0 | – | 1.4 |

Oracle single-position patch success, weekday task B, calibration worlds 0–39 (`calib_patch_weekday.csv`; suffix_all = all tokens after X):

| position | it1_L12 | it1_post | it2_L12 | it2_post | it3_L12 | it3_post |
|---|---|---|---|---|---|---|
| X | 5.9 | 5.6 | 5.3 | 5.0 | 5.2 | 5.2 |
| last | 34.2 | 34.2 | 34.4 | 34.7 | 34.2 | 34.4 |
| n1 | 34.7 | 34.4 | 34.4 | 34.5 | 34.4 | 34.3 |
| n2 | 34.0 | 34.1 | 34.5 | 34.3 | 34.1 | 34.3 |
| suffix_all | – | 34.2 | – | 34.7 | – | 34.7 |

## month: calibration (100 calibration worlds; rules fixed in PILOT_V2_PLAN.md)

| task | prompt | clean acc. | eligible | best neutral position (it2_post oracle patch) | qualifies (≥ 0.5)? |
|---|---|---|---|---|---|
| A | Codebook … The selected day/month is X. Its code is | 100.0% | 100.0% | n1 (0.0%) | False |
| B | Codebook … Today is X. The code for {tomorrow, yesterday, the day after tomorrow} is (3 phrasings) | 0.6% | 0.0% | n1 (33.1%) | False |
| C | (no codebook) [lead-in] Today is X. {Tomorrow, Yesterday, The day after tomorrow} is (3 phrasings) | 71.4% | 68.6% | n1 (0.0%) | False |

Task B degradation (forward ops +1/+2 only; table = both answers + random others, never the mentioned class):

* 4-way: clean acc. source 29.4%, counterfactual 14.0%, eligible 1.6% (chance 25.0%)
* 2-way: clean acc. source 49.4%, counterfactual 44.5%, eligible 12.0% (chance 50.0%)
* decision: INCONCLUSIVE: clean accuracy < 0.6 even at 2-way → Task B **INCONCLUSIVE**; fallback Task C (no codebook) added as a logged deviation.

Oracle single-position patch success, month task C, calibration worlds 0–39 (`calib_patch_C_month.csv`; suffix_all = all tokens after X):

| position | it1_L12 | it1_post | it2_L12 | it2_post | it3_L12 | it3_post |
|---|---|---|---|---|---|---|
| X | 71.1 | 71.1 | 71.0 | 70.7 | 70.8 | 63.3 |
| last | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.7 |
| n1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Oracle single-position patch success, month task A, calibration worlds 0–39 (`calib_patch_month.csv`; suffix_all = all tokens after X):

| position | it1_L12 | it1_post | it2_L12 | it2_post | it3_L12 | it3_post |
|---|---|---|---|---|---|---|
| X | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 |
| last | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 |
| n1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| n2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| n3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| suffix_all | – | 0.0 | – | 0.0 | – | 0.4 |

Oracle single-position patch success, month task B, calibration worlds 0–39 (`calib_patch_month.csv`; suffix_all = all tokens after X):

| position | it1_L12 | it1_post | it2_L12 | it2_post | it3_L12 | it3_post |
|---|---|---|---|---|---|---|
| X | 0.6 | 0.6 | 0.6 | 0.6 | 1.0 | 1.2 |
| last | 33.1 | 33.1 | 33.1 | 33.1 | 32.9 | 32.7 |
| n1 | 33.1 | 33.1 | 33.1 | 33.1 | 33.1 | 33.1 |
| n2 | 33.0 | 33.1 | 33.0 | 33.1 | 33.1 | 33.1 |
| suffix_all | – | 33.0 | – | 33.1 | – | 33.1 |

## Cross-loop reader transfer on clean test states (A raw; loops 1–3)

| domain | task | position | site | input-embedding baseline | within-loop | cross-loop mean | worst cross | cross incl. loop 4 |
|---|---|---|---|---|---|---|---|---|
| month | A | X | post | 100.0 | 100.0 | 100.0 | 100.0 | 98.3 |
| month | A | X | L12 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| month | A | last | post | 8.3 | 100.0 | 32.9 | 13.1 | 42.3 |
| month | A | last | L12 | 8.3 | 100.0 | 16.6 | 8.4 | 28.0 |
| month | A | n1 | post | 8.3 | 100.0 | 31.2 | 8.4 | 39.1 |
| month | A | n1 | L12 | 8.3 | 100.0 | 20.8 | 8.3 | 26.5 |
| weekday | A | X | post | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| weekday | A | X | L12 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| weekday | A | last | post | 14.3 | 100.0 | 40.0 | 14.3 | 48.9 |
| weekday | A | last | L12 | 14.3 | 100.0 | 24.0 | 16.4 | 31.6 |
| weekday | A | n1 | post | 14.3 | 100.0 | 44.1 | 14.3 | 50.0 |
| weekday | A | n1 | L12 | 14.3 | 100.0 | 35.5 | 23.0 | 38.4 |
| month | C | X | post | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| month | C | X | L12 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| month | C | last | post | 8.3 | 100.0 | 43.9 | 18.6 | 50.3 |
| month | C | last | L12 | 8.3 | 99.9 | 19.9 | 10.0 | 29.5 |
| month | C | n1 | post | 8.3 | 33.4 | 16.8 | 11.8 | 18.1 |
| month | C | n1 | L12 | 8.3 | 33.2 | 19.7 | 8.7 | 18.9 |
| weekday | C | X | post | 100.0 | 100.0 | 98.5 | 91.1 | 98.1 |
| weekday | C | X | L12 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| weekday | C | last | post | 14.3 | 100.0 | 48.9 | 24.2 | 57.7 |
| weekday | C | last | L12 | 14.3 | 100.0 | 29.1 | 18.3 | 39.3 |

## Causal test (300 test worlds; pooled: target-only conditions over loops 1–3, transfer conditions over the 6 ordered pairs)

| domain | task | position | site | C0 identity | C1 native | C2 direct | C3 pred. transplant | C4 oracle src δ | C5 target patch | C8 random | eligible | eligible-only native / direct | local decode native / direct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| month | A | X | L12 | 0.0 | 99.2 | 92.2 | 98.1 | 99.7 | 100.0 | 0.0 | 100.0 | 99.2 / 92.2 | 100.0 / 94.6 |
| month | A | X | post | 0.0 | 98.7 | 82.3 | 91.6 | 96.5 | 99.8 | 0.0 | 100.0 | 98.7 / 82.3 | 100.0 / 87.7 |
| month | A | n1 | L12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 / 0.0 | 91.7 / 9.6 |
| month | A | n1 | post | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 / 0.0 | 97.8 / 22.1 |
| month | C | X | L12 | 0.0 | 70.7 | 69.6 | 68.4 | 69.2 | 71.0 | 0.0 | 68.3 | 99.9 / 98.6 | 100.0 / 100.0 |
| month | C | X | post | 0.0 | 67.0 | 62.9 | 61.3 | 63.3 | 68.7 | 0.6 | 68.3 | 95.2 / 89.3 | 100.0 / 98.6 |
| month | C | n1 | L12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 68.3 | 0.0 / 0.0 | 27.4 / 15.0 |
| month | C | n1 | post | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 68.3 | 0.0 / 0.0 | 24.3 / 14.2 |
| weekday | A | X | L12 | 0.0 | 92.6 | 72.3 | 89.5 | 99.4 | 100.0 | 0.0 | 100.0 | 92.6 / 72.3 | 96.4 / 85.8 |
| weekday | A | X | post | 0.0 | 94.5 | 76.8 | 84.7 | 95.1 | 99.2 | 0.0 | 100.0 | 94.5 / 76.8 | 99.7 / 75.8 |
| weekday | A | n1 | L12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 / 0.0 | 77.2 / 10.5 |
| weekday | A | n1 | post | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 / 0.0 | 96.7 / 29.0 |
| weekday | C | X | L12 | 5.2 | 77.7 | 76.9 | 77.2 | 77.2 | 78.2 | 5.3 | 71.1 | 98.6 / 97.8 | 100.0 / 99.9 |
| weekday | C | X | post | 5.2 | 74.8 | 67.1 | 70.1 | 72.7 | 77.1 | 5.9 | 71.1 | 95.3 / 83.3 | 99.8 / 81.4 |
| weekday | C | last | L12 | 5.0 | 5.6 | 5.4 | 5.6 | 5.5 | 5.4 | 5.3 | 71.1 | 0.6 / 0.5 | 15.2 / 3.3 |
| weekday | C | last | post | 5.1 | 5.8 | 6.3 | 5.8 | 5.9 | 6.4 | 6.0 | 71.1 | 0.6 / 1.1 | 31.1 / 13.4 |

Multi-position suffix patch (all tokens after X replaced by the counterfactual's, one loop's post-norm; worlds 0–99):

* month task A: loop 1 0.0%, loop 2 0.0%, loop 3 0.4%
* month task C: loop 1 0.0%, loop 2 0.0%, loop 3 0.9%
* weekday task A: loop 1 0.0%, loop 2 0.0%, loop 3 1.1%
* weekday task C: loop 1 5.4%, loop 2 5.4%, loop 3 7.6%

Per-pair results: `lexical_causal_results.csv`.
