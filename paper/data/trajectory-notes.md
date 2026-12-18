# Reading the progress data

[Figure 3](../figures/results/fig3-continual-merging.pdf) · [Transfer panels](../figures/results/fig3-transfer.pdf) · [Across-method table](details/progress-ten.csv) · [All measured stages](details/progress.csv)

**Training progress** refers to validation at optimizer steps 96, 192 and 384 for one fit. **Merge progress** refers to the model constructed from the source and the first $k$ independently trained specialists. The training checkpoint for every role is fixed before final evaluation. No point on the merge curve selects a checkpoint.

## Final ten-task balanced accuracy

| Backbone | Source | + IV-2a | + Upperlimb | + SEED-III | + Workload | + ADHD | Normalized AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| LEAF | 47.15 | 47.96 | 48.30 | 50.71 | 51.89 | 54.77 | 49.96 ± 0.90 |
| CBraMod | 39.34 | 39.52 | 40.92 | 40.30 | 42.58 | 45.09 | 41.11 ± 0.79 |
| REVE-base | 50.49 | 52.28 | 52.71 | 54.90 | 56.83 | 59.05 | 54.30 ± 0.62 |

Every column uses the **same ten tasks**, including future arrivals. Each entry averages seeds 0, 1 and 2 after computing the task mean within seed. AUC is $[a_0/2+a_1+a_2+a_3+a_4+a_5/2]/5$ in each seed. Report mean and sample SD in percent. A higher endpoint does not imply monotonic improvement. CBraMod drops at the third arrival.

## Denominators

For seed $s$, let $b_{d,k}$ be 100 times the mean class recall on dataset $d$ at stage $k$. Write $b_{i,k}$ for arrival $i$ under that indexing. Average datasets equally.

| CSV metric | Population and operation | Stages |
|---|---|---|
| `ten` | Five source and five arrival tasks irrespective of availability | 0–5 |
| `retention` | Original five source tasks | 0–5 |
| `all_arrivals` | All five arrivals, including future tasks | 0–5 |
| `seen` | Source tasks and arrivals through $k$ | 0–5 |
| `acquired` | Arrivals 1 through $k$ only | 1–5 |
| `plasticity` | Latest arrival, $b_{k,k}$ | 1–5 |
| `fwt` | Mean $b_{i,k}-b_{i,0}$ over $i>k$ | 0–4 |
| `bwt` | Mean $b_{i,k}-b_{i,i}$ over $i<k$, excluding source | 2–5 |
| `ood` | Five held-out motor datasets | Where evaluated |
| `blind_lr` | Eight datasets after restricting trials and standardizing hand labels | Where evaluated |

Only FWT and BWT use percentage points. In endpoint tables `src` is retention and `exp` is all arrivals. At stage 5, acquired and all arrivals coincide.

## Coverage

- The [figure table](fig3-ten.csv), [metric rows](fig3-trajectories.csv) and [per-task rows](fig3-per-task.csv) contain the seven plotted mergers and Joint10. Joint10 is a fixed full-data reference. The original source is the stage-zero reference. Neither underwent sequential refitting. Shading shows one sample SD across seeds for SEAM, WUDI and JNSP.
- For WUDI and JNSP, the new stage 1–4 evaluations use only the available specialists and the same final integrated trial rows. Stage 0 reuses source, stage 5 reuses the final evaluation. Their OOD and blind evaluations are available at the endpoints only.
- [Expanded progress](details/progress.csv) covers 13 merging rules on development and 15 on final for each backbone. It includes alternative kernels and internal controls. The [older export](locked-trajectories.csv) adds fixed references and some bank endpoints. Use [endpoints](details/endpoints.csv) for all four routers, ensemble and oracle. No missing intermediate bank measurements have been interpolated.
- [Training checkpoints](details/training-progress.csv) and [per-task histories](details/training-tasks.csv) are independent of the final curves. Use the `selected` field to distinguish validation snapshots from the retained checkpoint.
