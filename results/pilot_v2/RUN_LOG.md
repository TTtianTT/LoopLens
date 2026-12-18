# Pilot v2 run log

New GPU budget 6 GPU-h; used **3.78 GPU-h** over 28 Slurm jobs (B300q, 1 GPU each, `sbatch` only; from `sacct`). Cumulative with v1 (1.69 GPU-h): **5.47 GPU-h**.

| job | name | command | state | wall | GPU-h | peak GPU mem (GB) | log |
|---|---|---|---|---|---|---|---|
| 86384 | ll2-smoke | `scripts/v2_smoke.py` | COMPLETED | 00:01:09 | 0.019 | 6.9 | logs/v2/slurm-ll2-smoke-86384.out |
| 86385 | ll2-val-wd | `scripts/v2_stage8_transplant.py val weekday` | COMPLETED | 00:02:17 | 0.038 | 4.2 | logs/v2/slurm-ll2-val-wd-86385.out |
| 86386 | ll2-val-month | `scripts/v2_stage8_transplant.py val month` | COMPLETED | 00:04:55 | 0.082 | 4.9 | logs/v2/slurm-ll2-val-month-86386.out |
| 86387 | ll2-val-symbol | `scripts/v2_stage8_transplant.py val symbol` | COMPLETED | 00:05:39 | 0.094 | 5.2 | logs/v2/slurm-ll2-val-symbol-86387.out |
| 86388 | ll2-s9cal-wd | `scripts/v2_stage9_lexical.py calib weekday` | COMPLETED | 00:02:35 | 0.043 | 4.5 | logs/v2/slurm-ll2-s9cal-wd-86388.out |
| 86389 | ll2-s10 | `scripts/v2_stage10_layerwise.py` | CANCELLED by 2006 | 00:07:56 | 0.132 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s10-86389.out |
| 86391 | ll2-s8test-weekday | `scripts/v2_stage8_transplant.py run weekday test 300` | COMPLETED | 00:07:51 | 0.131 | 4.2 | logs/v2/slurm-ll2-s8test-weekday-86391.out |
| 86392 | ll2-s8test-month | `scripts/v2_stage8_transplant.py run month test 300` | COMPLETED | 00:18:30 | 0.308 | 4.9 | logs/v2/slurm-ll2-s8test-month-86392.out |
| 86393 | ll2-s8test-symbol | `scripts/v2_stage8_transplant.py run symbol test 300` | COMPLETED | 00:21:21 | 0.356 | 5.2 | logs/v2/slurm-ll2-s8test-symbol-86393.out |
| 86394 | ll2-s7clean-int | `scripts/v2_stage8_transplant.py clean integer test 300` | COMPLETED | 00:01:02 | 0.017 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s7clean-int-86394.out |
| 86395 | ll2-s9calB-wd | `scripts/v2_stage9_lexical.py calibB weekday` | COMPLETED | 00:00:33 | 0.009 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s9calB-wd-86395.out |
| 86396 | ll2-s11 | `scripts/v2_stage11_jacobian.py weekday month` | COMPLETED | 00:51:25 | 0.857 | 33.2 | logs/v2/slurm-ll2-s11-86396.out |
| 86397 | ll2-s9calC-wd | `scripts/v2_stage9_lexical.py calibC weekday` | COMPLETED | 00:01:20 | 0.022 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s9calC-wd-86397.out |
| 86398 | ll2-s12prep | `scripts/v2_stage12_dense.py prep` | COMPLETED | 00:00:29 | 0.008 | 3.9 | logs/v2/slurm-ll2-s12prep-86398.out |
| 86399 | ll2-s10 | `scripts/v2_stage10_layerwise.py` | COMPLETED | 00:15:33 | 0.259 | 7.4 | logs/v2/slurm-ll2-s10-86399.out |
| 86400 | ll2-s8conf-weekday | `scripts/v2_stage8_transplant.py run weekday confirm2 300` | COMPLETED | 00:07:40 | 0.128 | 4.2 | logs/v2/slurm-ll2-s8conf-weekday-86400.out |
| 86401 | ll2-s8conf-month | `scripts/v2_stage8_transplant.py run month confirm2 300` | COMPLETED | 00:18:04 | 0.301 | 4.9 | logs/v2/slurm-ll2-s8conf-month-86401.out |
| 86402 | ll2-s8conf-symbol | `scripts/v2_stage8_transplant.py run symbol confirm2 300` | COMPLETED | 00:20:48 | 0.347 | 5.2 | logs/v2/slurm-ll2-s8conf-symbol-86402.out |
| 86403 | ll2-s7conf-int | `scripts/v2_stage8_transplant.py clean integer confirm2 300` | COMPLETED | 00:00:38 | 0.011 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s7conf-int-86403.out |
| 86406 | ll2-s9test-wd | `scripts/v2_stage9_lexical.py test weekday A,C` | COMPLETED | 00:07:06 | 0.118 | 4.3 | logs/v2/slurm-ll2-s9test-wd-86406.out |
| 86407 | ll2-s12test | `scripts/v2_stage12_dense.py test` | COMPLETED | 00:00:55 | 0.015 | 3.9 | logs/v2/slurm-ll2-s12test-86407.out |
| 86408 | ll2-s13-weekday | `scripts/v2_stage13_shared.py test weekday` | COMPLETED | 00:01:07 | 0.019 | 4.2 | logs/v2/slurm-ll2-s13-weekday-86408.out |
| 86409 | ll2-s13-month | `scripts/v2_stage13_shared.py test month` | COMPLETED | 00:02:11 | 0.036 | 4.9 | logs/v2/slurm-ll2-s13-month-86409.out |
| 86410 | ll2-s13-symbol | `scripts/v2_stage13_shared.py test symbol` | COMPLETED | 00:02:26 | 0.041 | 5.2 | logs/v2/slurm-ll2-s13-symbol-86410.out |
| 86415 | ll2-s9cal-mo | `scripts/v2_stage9_lexical.py calib month` | COMPLETED | 00:05:51 | 0.098 | 5.2 | logs/v2/slurm-ll2-s9cal-mo-86415.out |
| 86416 | ll2-s9calB-mo | `scripts/v2_stage9_lexical.py calibB month` | COMPLETED | 00:00:43 | 0.012 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s9calB-mo-86416.out |
| 86417 | ll2-s9calC-mo | `scripts/v2_stage9_lexical.py calibC month` | COMPLETED | 00:01:15 | 0.021 | not recorded (no info file for this step) | logs/v2/slurm-ll2-s9calC-mo-86417.out |
| 86422 | ll2-s9test-mo | `scripts/v2_stage9_lexical.py test month A,C` | COMPLETED | 00:15:22 | 0.256 | 5.0 | logs/v2/slurm-ll2-s9test-mo-86422.out |
