# Pilot v5 run log

All GPU work as single-GPU `sbatch` jobs (`scripts/slurm/gpu_job.sbatch`, B300); no foreground srun.

| job | name | state | elapsed | GPUs | GPU-h | peak mem (GB) |
|---|---|---|---|---|---|---|
| 86723 | ll5-smoke-ouro | COMPLETED | 00:01:05 | 1 | 0.018 | nan |
| 86724 | ll5-smoke-qwen | COMPLETED | 00:00:36 | 1 | 0.010 | nan |
| 86732 | ll5-smoke2-ouro | COMPLETED | 00:01:15 | 1 | 0.021 | nan |
| 86733 | ll5-smoke2-qwen | COMPLETED | 00:00:35 | 1 | 0.010 | nan |
| 86737 | ll5-smoke-qwen32 | COMPLETED | 00:01:20 | 1 | 0.022 | nan |
| 86738 | ll5-smoke-o26 | COMPLETED | 00:01:25 | 1 | 0.024 | nan |
| 86755 | ll5-s26smoke-weekday | COMPLETED | 00:02:07 | 1 | 0.035 | 19.2 |
| 86756 | ll5-s26smoke-month | COMPLETED | 00:03:55 | 1 | 0.065 | 24.7 |
| 86820 | ll5-s26x-weekday | COMPLETED | 00:04:08 | 1 | 0.069 | 20.4 |
| 86821 | ll5-s26x-month | COMPLETED | 00:08:15 | 1 | 0.138 | 26.6 |
| 86822 | ll5-s28smoke-weekday | COMPLETED | 00:01:24 | 1 | 0.023 | 21.7 |
| 86846 | ll5-s29smoke-weekday | COMPLETED | 00:00:51 | 1 | 0.014 | 13.0 |
| 86847 | ll5-s27smoke | COMPLETED | 00:07:04 | 1 | 0.118 | 37.8 |
| 86855 | ll5-s30smoke-weekday | FAILED | 00:00:55 | 1 | 0.015 | nan |
| 86856 | ll5-s31smoke | COMPLETED | 00:05:02 | 1 | 0.084 | nan |
| 86857 | ll5-s32smoke-month | COMPLETED | 00:01:43 | 1 | 0.029 | 48.5 |
| 86860 | ll5-s30smoke-weekday | COMPLETED | 00:01:00 | 1 | 0.017 | 13.0 |
| 86861 | ll5-s28x-weekday | COMPLETED | 00:01:46 | 1 | 0.029 | 22.9 |
| 86862 | ll5-s29x-weekday | COMPLETED | 00:01:07 | 1 | 0.019 | 13.1 |
| 86863 | ll5-s28x-month | COMPLETED | 00:02:47 | 1 | 0.046 | 30.6 |
| 86864 | ll5-s29x-month | COMPLETED | 00:01:53 | 1 | 0.031 | 14.9 |
| 86865 | ll5-s27x | COMPLETED | 00:10:57 | 1 | 0.182 | 37.8 |
| 86867 | ll5-s30x-weekday | COMPLETED | 00:01:24 | 1 | 0.023 | 13.0 |
| 86868 | ll5-s30x-month | COMPLETED | 00:01:57 | 1 | 0.033 | 18.7 |
| 86869 | ll5-s31x | COMPLETED | 00:07:14 | 1 | 0.121 | 28.6 |
| 86870 | ll5-s32x-month | COMPLETED | 00:02:37 | 1 | 0.044 | 50.9 |
| 86873 | ll5-s31smoke2 | COMPLETED | 00:05:23 | 1 | 0.090 | 28.6 |
| 86877 | ll5-c26-weekday | COMPLETED | 00:17:00 | 1 | 0.283 | 27.5 |
| 86878 | ll5-c26-month | COMPLETED | 00:35:16 | 1 | 0.588 | 37.6 |
| 86879 | ll5-c27 | COMPLETED | 00:23:40 | 1 | 0.394 | 34.8 |
| 86880 | ll5-c28-weekday | COMPLETED | 00:04:13 | 1 | 0.070 | 30.1 |
| 86881 | ll5-c28-month | COMPLETED | 00:07:15 | 1 | 0.121 | 41.6 |
| 86882 | ll5-c29-weekday | COMPLETED | 00:02:46 | 1 | 0.046 | 13.5 |
| 86883 | ll5-c29-month | COMPLETED | 00:04:46 | 1 | 0.079 | 15.7 |
| 86884 | ll5-c32-weekday | COMPLETED | 00:04:41 | 1 | 0.078 | 54.2 |
| 86885 | ll5-c32-month | COMPLETED | 00:10:54 | 1 | 0.182 | 74.1 |
| 86886 | ll5-c30-weekday | COMPLETED | 00:03:52 | 1 | 0.064 | 13.2 |
| 86887 | ll5-c30-month | COMPLETED | 00:05:58 | 1 | 0.099 | 18.8 |
| 86888 | ll5-c31 | COMPLETED | 00:19:11 | 1 | 0.320 | 28.6 |

**v5 total: 3.65 GPU-h** (cap 6.0); cumulative v1-v5 = 1.69 + 3.78 + 3.38 + 2.71 + 3.65 = 15.21 GPU-h.
Failed / cancelled jobs: 1 ([{'job': '86855', 'name': 'll5-s30smoke-weekday', 'state': 'FAILED', 'elapsed': '00:00:55', 'gpus': 1, 'gpu_h': 0.015277777777777777, 'start': '2026-12-18T22:31:12', 'end': '2026-12-18T22:32:07'}])

Disk (new): `cache/pilot_v5` 407M, `results/pilot_v5` 761M, `figures/v5` 5.3M.

Seeds: random directions / bases `seed_for(namespace, domain, stage, ...)` = SeedSequence([20261219, sha256(parts)]) (see configs/pilot_v5_confirm.json); bootstrap seed 3101 (B = 2000); world generator `looplens-codebook/{ns}/{domain}/{k}`.
