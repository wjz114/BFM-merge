# WUDI and JNSP on the original final splits

Balanced accuracy in percent, averaged over seeds 0–2. The ten-task column reports sample SD across seeds. Source and GAST-Mean use the original evaluation for comparison. The five OOD and eight blind datasets overlap.

| Backbone | Method | Ten tasks | Sources | Arrivals | OOD | Blind LR |
|---|---|---:|---:|---:|---:|---:|
| LEAF | source | 47.15 ± 1.35 | 53.11 | 41.19 | 53.54 | 58.68 |
| LEAF | wudi | 44.14 ± 1.67 | 35.44 | 52.84 | 49.74 | 51.21 |
| LEAF | jnsp | 48.28 ± 3.05 | 42.07 | 54.49 | 51.21 | 53.39 |
| LEAF | gast_mean | 54.77 ± 0.40 | 51.40 | 58.14 | 52.91 | 58.47 |
| CBraMod | source | 39.34 ± 0.52 | 40.44 | 38.23 | 50.09 | 52.49 |
| CBraMod | wudi | 40.99 ± 0.66 | 34.12 | 47.87 | 51.10 | 53.17 |
| CBraMod | jnsp | 39.51 ± 0.51 | 36.09 | 42.93 | 50.45 | 51.86 |
| CBraMod | gast_mean | 45.09 ± 0.63 | 39.32 | 50.85 | 51.09 | 54.57 |
| REVE-base | source | 50.49 ± 0.23 | 61.25 | 39.73 | 56.56 | 61.29 |
| REVE-base | wudi | 49.34 ± 1.51 | 42.41 | 56.27 | 52.52 | 54.31 |
| REVE-base | jnsp | 53.31 ± 0.98 | 54.68 | 51.94 | 55.74 | 58.28 |
| REVE-base | gast_mean | 59.05 ± 0.92 | 60.95 | 57.15 | 56.93 | 63.02 |

Both external methods use unit gain and the shared EEG classifier adaptation described in the [fixed protocol](../FINAL.md). No KRR substitution or gain search was used. The earlier development sweep is excluded. These cohorts have been evaluated before. Seed variation alone does not establish significance.

All 207 source confusion matrices matched the archive. Each backbone used 49,194 native trials per seed. The 45 dataset records contain the per-seed class counts and scores. See [aggregates](comparison.csv).

From the parent folder run `python -B final_test.py reve --gpu 1`, `python -B final_test.py leaf cb --gpu 0` and `python -B final_report.py`. Completed records are reused.
