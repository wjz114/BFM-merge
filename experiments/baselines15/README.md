# GAST baseline comparison on development data

The [protocol](PROTOCOL.md) fixes 31 configurations per backbone, 3 seeds and 10 validation tasks. Each seed sees 34,195 validation trials. The [full table](results/summary.csv) includes unit gains, all other candidates, the selections by mean development score, per-seed scores, sample SD and source and arrival breakdowns. Each task contributes equally. Scores use percentages. Development selection and evaluation use the same rows.

## Validation results

Ten-task balanced accuracy in percent. Each cell gives mean ± seed SD. Parentheses indicate selected gain. All 270 control confusion matrices reproduce the archived validation counts.

| Configuration | LEAF | CBraMod | REVE-base |
|---|---:|---:|---:|
| naive | 57.15 ± 0.63 | 43.46 ± 0.73 | 59.78 ± 0.55 |
| mean_transport | 56.67 ± 1.97 | 44.11 ± 0.64 | 59.99 ± 0.89 |
| no_transport | 56.90 ± 1.01 | 43.19 ± 0.76 | 60.13 ± 0.56 |
| gast_mean | 57.81 ± 0.80 | 44.00 ± 1.11 | 60.87 ± 0.78 |
| ta_direct | 53.17 ± 0.24 (0.2) | 42.36 ± 2.12 (0.5) | 55.80 ± 0.66 (0.5) |
| ta_krr | 56.79 ± 1.12 (0.2) | 43.73 ± 0.74 (0.2) | 60.06 ± 0.59 (0.2) |
| ta_head | 57.25 ± 0.59 (1) | 43.57 ± 0.43 (0.2) | 59.93 ± 0.59 (1) |
| wudi_direct | 54.31 ± 1.61 (0.2) | 41.61 ± 1.95 (0.5) | 57.99 ± 0.78 (0.5) |
| wudi_krr | 57.14 ± 1.24 (0.2) | 42.63 ± 0.64 (0.2) | 60.23 ± 0.80 (0.5) |
| wudi_head | 57.21 ± 0.66 (0.5) | 43.10 ± 0.60 (0.2) | 59.99 ± 0.71 (1) |
| jnsp_direct | 54.94 ± 2.32 (0.5) | 39.57 ± 0.84 (0.5) | 57.00 ± 1.02 (0.5) |
| jnsp_krr | 56.19 ± 0.91 (0.2) | 41.18 ± 1.02 (0.2) | 59.01 ± 0.85 (0.5) |
| jnsp_head | 57.03 ± 0.62 (0.2) | 42.45 ± 0.42 (1) | 59.91 ± 0.62 (1) |

## What each comparison measures

The direct versions adapt each paper's weight operator to a shared EEG classifier. WUDI updates linear matrices. JNSP updates matrices with both dimensions at least 64. Other parameters stay at source in these two versions. Task Arithmetic (TA) updates all parameters. The KRR versions replace text-consuming matrices with the semantic fit from the ordinary baseline. The whole-head versions substitute that baseline's entire head and change only the top encoder. The three choices disentangle head design from the encoder merge. No method receives a task-specific test head.

The factorization study uses the same averaged top layers in all four cells. Residual files contain the Frobenius distance between normalized projections before and after mapping, in that order. Each pair describes a source or specialist projection. Interpret these as weight-space diagnostics. They omit activation distributions and nonlinearities.

## Reproduction

From this directory on the original host using the project Python, run the following commands.

```sh
python -B ../../tests/test_baselines15.py
python -u -B run_dev.py reve --gpu 1
python -u -B reproduce.py leaf
python -u -B reproduce.py cb
python -B summarize.py
```

The original two-thread run of LEAF and CBraMod is retained in results/leaf and results/cb. Two CBraMod seed 1 no-transport confusion matrices each had a single prediction count shift compared with the archive. Running check_controls.py showed that the two-thread merge differed from the archived tensors by at most 9.17e-7. With the archived four-thread CPU setting, all nine CBraMod control states matched byte-for-byte. The reproduction script uses four threads for building the dual-backbone banks and two for scoring. The summary reads results/dual4/{leaf,cb} and results/reve. Completed shards are reused on restart. For an independent rerun, use a fresh experiment output directory.
