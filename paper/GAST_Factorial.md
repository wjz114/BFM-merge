# GAST component ablation

**Table 2. Full factorial ablation on the original final splits.** Ten-task balanced accuracy in percent, mean ± sample SD over seeds 0–2. S fits semantic responses, P protects the source subspace and T transports downstream weights. Mean averages the source and five expert checkpoints. All cells retain the language-conditioned classifier.

| Modules | LEAF | CBraMod | REVE-base |
|---|---:|---:|---:|
| Mean | 49.54 ± 0.73 | 39.80 ± 0.17 | 53.91 ± 0.93 |
| T | 49.46 ± 0.61 | 39.93 ± 0.16 | 54.05 ± 0.67 |
| P | 51.09 ± 1.37 | 40.32 ± 0.86 | 53.78 ± 0.65 |
| P + T | 51.11 ± 1.34 | 40.93 ± 1.60 | 54.29 ± 0.43 |
| S | 53.27 ± 1.56 | 43.85 ± 0.60 | 57.98 ± 0.66 |
| S + T | 53.42 ± 0.48 | 44.98 ± 0.63 | 58.32 ± 0.48 |
| S + P | 53.92 ± 0.48 | 43.71 ± 0.65 | 58.58 ± 1.16 |
| S + P + T | 54.77 ± 0.40 | 45.09 ± 0.63 | 59.05 ± 0.92 |

**Interpretation.** Semantic regression has the largest marginal effect on all three backbones. Transport helps most in the full configuration on CBraMod (+1.37 pp), whereas the contribution of protection in that configuration is largest on LEAF (+1.35 pp). CBraMod's full model leads S + T by just 0.10 pp on the final split, reversing the 0.11 pp development deficit. The paired interval spans zero. Treat this as a small, uncertain difference.

## Effects on ten-task balanced accuracy

Each main effect averages four paired on-minus-off differences. Each pair interaction averages the difference of differences over the third factor. SPT is the change in the P × T interaction when S is enabled. The full-model contrasts below answer what happens when one component is removed while keeping both others enabled. Units are percentage points.

| Contrast | LEAF | CBraMod | REVE-base |
|---|---:|---:|---:|
| S | +3.54 [+2.64, +4.48] | +4.16 [+3.15, +5.13] | +4.48 [+3.68, +5.27] |
| P | +1.30 [+0.67, +2.01] | +0.37 [+0.14, +0.60] | +0.36 [+0.00, +0.72] |
| T | +0.23 [-0.27, +0.73] | +0.81 [+0.59, +1.01] | +0.37 [+0.22, +0.50] |
| SP | -0.61 [-1.12, -0.04] | -0.77 [-1.03, -0.51] | +0.62 [+0.24, +1.00] |
| ST | +0.53 [+0.03, +1.04] | +0.88 [+0.57, +1.22] | +0.08 [-0.10, +0.28] |
| PT | +0.40 [-0.35, +1.27] | +0.36 [+0.14, +0.56] | +0.25 [+0.11, +0.39] |
| SPT | +0.61 [+0.06, +1.15] | -0.24 [-0.85, +0.45] | -0.23 [-0.56, +0.09] |
| Full minus uniform mean | +5.23 [3.65, 6.74] | +5.29 [4.21, 6.36] | +5.15 [4.07, 6.23] |
| Full minus model without S | +3.66 [+2.62, +4.71] | +4.16 [+3.13, +5.16] | +4.77 [+3.94, +5.59] |
| Full minus model without P | +1.35 [+0.45, +2.43] | +0.10 [-0.17, +0.36] | +0.74 [+0.29, +1.19] |
| Full minus model without T | +0.85 [+0.11, +1.69] | +1.37 [+1.10, +1.64] | +0.47 [+0.26, +0.69] |
| P × T when S = 0 | +0.09 [-0.57, +0.85] | +0.48 [+0.14, +0.83] | +0.36 [+0.20, +0.52] |
| P × T when S = 1 | +0.70 [-0.22, +1.73] | +0.24 [-0.18, +0.67] | +0.13 [-0.12, +0.39] |

The P × T interaction is positive on all three backbones when averaged over S. On LEAF its interval includes zero. The S × P interaction changes sign across backbones. The data provide limited support for a common three-way interaction.

## Scope and verification

The three seeds share evaluation subjects. Intervals use 10,000 paired participant bootstrap draws over 118 known clusters, shared OpenBMI draws and diagnosis strata for ADHD. Seed-averaged class counts preserve the pooled task metric. These are exploratory marginal intervals without multiplicity correction. They condition on the ten tasks and historical partitions. SEED uses within-person trial splits.

P changes the entire protected update, including the complementary TSV update. S off averages text-conditioned matrices. With T on, direct linear blocks are mapped to merged coordinates before that average. The design keeps prompts and top-layer averages fixed. It cannot establish the effect of removing language entirely.

All 621 native and blind control matrices for S, S + P and full GAST matched the archive. Each seed and backbone covered 49,194 native trials across 15 datasets. The eight-domain blind evaluation overlaps the native tasks.

[Protocol](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/PROTOCOL.md) · [Cell scores](data/factorial-cells.csv) · [Paired effects](data/factorial-effects.csv) · [Per-task scores](data/factorial-tasks.csv)
