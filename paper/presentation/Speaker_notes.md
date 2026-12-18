# Presenting SEAM

[Editable PowerPoint](SEAM.pptx) · [PDF handout](SEAM.pdf) · [Writing index](../README.md)

Use all slides for a 12–15 minute talk. For a five-minute version, use slides 1, 2, 5, 7, 8, 10 and 13. The PowerPoint has editable text, numbers and shapes. Figures are embedded PNGs. Use the matching PDF or SVG in the figures folder for publication. The PDF handout uses the same content and layout with locally rendered fonts.

## 1. Consolidating EEG specialists with SEAM

Open with a hand-imagery decoder. A collaborator sends weights for a four-class task, then another sends a workload model. Can we put these capabilities into one deployable model without exchanging the original training recordings?

[SEAM_Motivation.md](../SEAM_Motivation.md) · [SEAM_ICML_Outline.md](../SEAM_ICML_Outline.md)

## 2. What does the first output mean?

Read the first column aloud. Right and Left occupy different positions in OpenBMI and Cho2017. IV-2a adds Foot and Tongue. Class names specify the task, but two independently adapted projections can encode evidence for a class in different coordinates.

[datasets.csv](../data/details/datasets.csv) · [SEAM_Motivation.md](../SEAM_Motivation.md)

## 3. All five specialists start from the same source

Each specialist trains on its own task. The stage-k merger sees the source, the first k specialists and their task descriptions. It can revisit original checkpoints. At inference we supply EEG, an instruction and the candidate classes.

[sequential-arrivals.pdf](../figures/methods/sequential-arrivals.pdf) · [Training.md](../reference/Training.md)

## 4. Three backbones share the same merge rule

Each row describes a separate experiment. Every merger within a row gets identical selected checkpoints. LEAF uses a spectral readout in addition to neural tokens. CBraMod and REVE summarize neural activity by electrode. We never average weights across backbones.

[Architecture.md](../reference/Architecture.md) · [parameters.csv](../data/details/parameters.csv)

## 5. How SEAM combines the checkpoints

Walk through the operators in computation order. Source readouts identify a protected subspace. Transport adjusts downstream keys, values and direct readouts for a changed projection. Finally, the semantic regression fits the outputs requested by each task’s text anchors.

[merge-step.pdf](../figures/methods/merge-step.pdf) · [SEAM_Methodology.md](../SEAM_Methodology.md)

## 6. A small regression connects the task descriptions

Use the first task instruction and the candidate labels to build normalized 768-dimensional anchors. For each text-conditioned matrix, solve a 31 by 31 system at the endpoint. The target is a weight response, so no calibration EEG is needed.

[language-alignment.pdf](../figures/methods/language-alignment.pdf) · [anchor-steps.csv](../data/details/anchor-steps.csv)

## 7. SEAM leads the six direct mergers on all three backbones

Report ten-task balanced accuracy on the fixed final cohorts. Compute the mean across datasets within each seed, then show the mean and sample SD across seeds 0–2. WUDI and JNSP use the shared EEG classifier adaptation. The results cover these six methods under the recorded settings. The comparison excludes routed banks and internal KRR controls.

[results-wide.csv](../data/details/results-wide.csv) · [wudi-jnsp-final.csv](../data/wudi-jnsp-final.csv)

## 8. Ten-task accuracy rises as specialists arrive

Read across each row. The ten-task population is fixed even before an expert arrives. The acquired-task average grows its denominator. The Joint10 line represents training on all ten tasks. WUDI and JNSP use measured intermediate results. The CBraMod dip between stages two and three rules out a monotonicity claim.

[fig3-continual-merging.pdf](../figures/results/fig3-continual-merging.pdf) · [fig3-ten.csv](../data/fig3-ten.csv)

## 9. New tasks improve while source accuracy declines

Compare SEAM with the same-seed unmerged source. The arrival and original-task means each use five datasets, with equal weights. The ten-task mean is exactly halfway between them before rounding. Each change is calculated before rounding the endpoints.

[endpoints.csv](../data/details/endpoints.csv) · [SEAM_Experiments.md](../SEAM_Experiments.md)

## 10. Semantic regression has the largest average effect

Switch each module on and off while averaging over the other two switches. The marginal effect of S is 3.54, 4.16 and 4.48 points. Keep this separate from full-minus-one comparisons. All eight models use language-conditioned heads, so this experiment isolates the merge operators.

[factorial-cells.csv](../data/factorial-cells.csv) · [factorial-effects.csv](../data/factorial-effects.csv)

## 11. The head moves closer to all 14 specialist targets

The stars represent exact agreement with a specialist head response. Grey uses P and T only. Teal adds S. Average errors under alternate wordings decrease for every arrival class. Angles only organize the labels. The measurement precedes EEG scoring and cannot establish per-class accuracy gains.

[semantic-class-errors.pdf](../figures/results/semantic-class-errors.pdf) · [semantic-class-errors.csv](../data/semantic-class-errors.csv)

## 12. How do the same EEG trials look after the merge?

These are three selected REVE-base sessions. All trials are included within each session. Average logits over three seeds and project them into the same two axes fitted to the specialist class means in that row. Stars identify the specialist means. The densities illustrate response geometry. Use the factorial table for the aggregate effect.

[semantic-clusters.pdf](../figures/results/semantic-clusters.pdf) · [factorial-effects.csv](../data/factorial-effects.csv)

## 13. One model saves storage at a cost in accuracy

The prompt router can also use one forward pass. Its specialist bank is more accurate. Compare the cost of storing a folded SEAM model against the estimate for a shared base plus factorized adapters and heads. The original checkpoints can still be needed to build later stages. Close with the acquisition and retention result.

[storage.csv](../data/storage.csv) · [results-wide.csv](../data/details/results-wide.csv)
