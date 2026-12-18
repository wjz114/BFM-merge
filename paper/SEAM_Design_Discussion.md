# Why SEAM uses these components and tests

This note connects the [method](SEAM_Methodology.md) to the [experimental evidence](SEAM_Experiments.md). It distinguishes the motivation for each design choice from what the later measurements establish. See the [development history](reference/Evidence.md#development-history) for earlier proposals and protocols.

## 1. Why consolidate if prompts can route to specialists?

The motivating constraint is deployment with one set of weights. A bank is a credible alternative because the instruction and candidate classes can identify the task even without a dataset ID. In the [locked comparison](data/locked-all-methods.csv), prompt routing matches the native-task oracle and beats SEAM on every backbone. A bank can also make one EEG forward pass.

**Decision.** Include prompt routing in the main deployment comparison alongside the six-pass ensemble and pooled-data Joint10. The argument for consolidation is lower resident tensor storage at a measurable accuracy cost. A compact adapter bank narrows the storage gap, particularly for REVE-base. A latency claim would require measurements beyond tensor counts.

## 2. Why adapt only the final two blocks?

Independent adaptation must provide enough capacity to learn a new task while keeping representations sufficiently compatible for later merging. Freezing the earlier blocks also lets specialists reuse the same lower encoder. The [pilot study](reference/Evidence.md#development-history) raised the concern that early tokenizer changes would be amplified through the network.

The [three-seed LEAF depth test](data/details/depth.csv) used a common neural head across the three depth settings. Its arrival scores are separate from the main LEAF spectral-head experiment.

| LEAF adaptation | Independent specialist mean (%) | Merged arrival mean (%) | Mean merged-to-specialist ratio (%) |
|---|---:|---:|---:|
| Head only | 49.85 | 45.69 | 91.64 |
| Head and top two blocks | 50.14 | 45.49 | 90.73 |
| Head, top two blocks and tokenizer | 60.34 | 47.53 | 78.76 |

**Decision.** Keep the registered top-two configuration across backbones. Adding the tokenizer increased specialist accuracy by 10.20 points and merged accuracy by 2.04 points. The gap widened, but absolute merged accuracy improved. These results support a discussion of how much specialist improvement survives consolidation. They do not establish an optimal adaptation depth.

## 3. Why fit semantic responses instead of averaging text weights?

A classifier trained on two hand classes and one trained on four movement classes need to respond to different sets of queries. Weight averaging gives the same coefficient to every checkpoint even where a specialist never trained on the requested label set. Semantic regression asks each checkpoint for the responses it learned at its own class anchors. Shared or similar anchors then couple related tasks in the linear kernel.

Two controls answer distinct questions.

- **Does the fit help?** In the [factorial study](SEAM_Factorial.md), switching on semantic regression adds 3.54, 4.16 and 4.48 pp on average over the other two switches. Every cell retains the language-conditioned classifier. This tests the fitting rule.
- **Do cross-task relations matter?** The [relation controls](reference/Training.md#3-merge-settings-and-controls) hold the anchors used to extract and synthesize responses fixed. They change the relationship matrix used in the solve. The task-ID control removes cross-task similarities, the shuffle control disrupts class correspondence, and the manual control encodes selected label relationships.

| Relation used in the solve | LEAF | CBraMod | REVE-base |
|---|---:|---:|---:|
| Separate task-ID blocks | 50.70 | 42.93 | 56.40 |
| Shuffled correspondence | 46.23 | 41.06 | 49.44 |
| Manual concepts | 45.11 | 40.21 | 45.76 |
| Language anchors | 54.77 | 45.09 | 59.05 |

**Decision.** Use the language kernel and report the [control scores](data/locked-all-methods.csv) as evidence about cross-task relationships. The strongest claim concerns the accuracy of fitting responses under this kernel. The controls do not test removing language from training or demonstrate that EEG embeddings cluster around text vectors.

## 4. Why combine subspace protection and transport?

Protection chooses how much each projection can change in different output directions. Transport addresses how the next layer reads the changed projection. For example, if the merged electrode projection rotates a direction that a specialist uses for discrimination, averaging the old readout vectors can preserve their magnitudes while changing their scores. The transport objective measures this mismatch directly for a normalized linear interface.

**Why a conservative update in the source span?** Freezing that span would rule out any specialist change along directions already used by the source. Uniform averaging everywhere can dilute specialist directions. The implemented rule averages updates in the selected source span and uses a scaled task singular vector update in its complement. The P switch changes this entire combination. It does not isolate the effect of the projector from the complementary update or its scale.

**Why transport selectively?** A downstream linear weight has a well-defined change of coordinates. A channel-wise variance generally depends on cross-channel covariances after rotation. Applying the same map to a vector of variances lacks that justification. Direct normalized readouts use an approximation, and the method leaves nonlinear variance blocks untransported.

**Decision.** Use all eight [factorial cells](data/factorial-cells.csv). Removing T from the full method costs 0.85, 1.37 and 0.47 pp. Removing P costs 1.35, 0.10 and 0.74 pp. The CBraMod P interval spans −0.17 to +0.36 pp. Report the interaction estimates alongside conditional effects. In particular, the small CBraMod contrast leaves the incremental value of protection uncertain there.

## 5. Why keep SEAM as the primary configuration?

The [original protocol](reference/Evidence.md#study-protocols) specifies averaging folded top weights as the primary rule. SEAM-TSV changes how those weights are combined. SEAM already uses task singular vectors inside the protected bottleneck update. The [covariance extension](reference/Evidence.md#study-protocols) adds rank-32 activation summaries from training EEG and changes both top-layer merging and selected transport maps.

| Variant | Merge input beyond checkpoints and text | LEAF | CBraMod | REVE-base |
|---|---|---:|---:|---:|
| SEAM | None | 54.77 | 45.09 | 59.05 |
| SEAM-TSV | None | 54.77 | 45.59 | 59.08 |
| SEAM-Cov | Activation summaries | 54.71 | 46.08 | 59.03 |

**Decision.** Keep one primary configuration across backbones. Report [both variants](data/locked-all-methods.csv) in the supplement, including SEAM-Cov's higher CBraMod score. Selecting the highest final score per backbone would turn the test set into a selection criterion. The covariance comparison also changes what information the merger receives.

## 6. Which comparisons answer the paper's questions?

| Question | Comparison | Interpretation |
|---|---|---|
| Did incorporation help? | SEAM versus the same unmerged source, separately on arrivals and original tasks | Acquisition and the cost to existing tasks |
| How competitive is one checkpoint? | Direct published merging methods at fixed settings, including WUDI and JNSP with the shared EEG interface disclosed | Matched comparison within the tested settings |
| Which operation matters? | All eight combinations of S, P and T, including semantic KRR alone | Internal module effects and interactions |
| Does the model benefit before an expert arrives? | Unseen tasks versus the same-seed source at each prefix | Forward transfer, with all three aggregate intervals crossing zero |
| Is a single checkpoint worthwhile? | Prompt bank, ensemble and Joint10 with storage and data access reported | Deployment trade-offs under different resource assumptions |

Earlier gain searches and external methods combined with semantic KRR are excluded from the published-method comparison. The [additional final tests](reference/Training.md#4-comparison-settings) use direct, unit-gain operators. Historical splits and the small final cohorts limit generalization beyond this benchmark.

## 7. Which visual evidence belongs in the manuscript?

For the semantic fit, use the [14-class figure](figures/results/semantic-class-errors.pdf). Each class has its own line, so readers can compare errors directly across tasks with two, three or four candidates. The remaining gap on each line is the full-dimensional relative error. The arrangement of the lines does not encode similarities between classes.

The [supplementary triangles](figures/results/semantic-alignment.pdf) show both three-class arrivals. Their three canonical specialist targets define a plane. Two targets define a line, and four can require three dimensions. The class counts come from the datasets. A projected point can lie close to a target while missing it in other dimensions. The [EEG check](data/semantic-alignment.csv) tests rewording while keeping the candidate labels fixed, so it cannot establish transfer to unseen class names.

Table 2 quantifies average module effects. Figure 3 tracks performance as specialists arrive. [Figure 4](figures/results/fig4-expert-recovery.pdf) connects the actual language kernel to the question of which specialist decisions survive consolidation. The paired comparison of cells 000 and 100 isolates the semantic fit while holding the merged encoder fixed. The full model adds protection and transport together. The all-trial gap in panel (c) complements the conditional recovery measure in panel (b). The [relation controls](data/locked-all-methods.csv) in Section 3 test the choice of kernel separately.

[Figure 5](figures/results/fig5-response-geometry.pdf) compares the same trial across two models. Two distributions can overlap even when the models respond to different trials. Pairing the true-class margins makes that distinction visible. A normalized scale prevents high-logit models from dominating the shared plot. We pool backbones for display and retain every task, backbone and seed in the [checks](data/fig5-response-checks.csv). Agreement includes mistakes, so interpret it alongside Figure 4 and native balanced accuracy.

The [three-page supplement](figures/results/arrival-response-maps.pdf) uses all candidate scores and places empirical specialist class centers after projection. The [ten-task feature maps](figures/results/umap-tasks.pdf) average across all candidate queries. Both approaches avoid selecting an intermediate feature with the answer label.

If only one analysis figure fits after Figure 3, prioritize the alternate-instruction comparison for the semantic mechanism and retain the trial analysis in the supplement. Cells 011 and 111 isolate semantic regression with protection and transport enabled. Cells 000 and 100 do so under the simpler averaging rule.

## 8. Why keep the original LEAF encoder?

The [encoder substitution](data/details/enhanced.csv) replaces the original dual tower with the single causal tower while retaining the spectral readout and the frozen text bank. The new architecture needs its own adapted weights. We trained a fresh source and five specialists for each of seeds 0–2. The original main comparisons use the same dual-tower experts within each seed.

| Final split or cost measure | Original LEAF | LEAF Enhanced |
|---|---:|---:|
| Ten-task BAcc (%) | 54.77 ± 0.40 | 54.84 ± 1.30 |
| Normalized ten-task AUC (%) | 49.96 ± 0.90 | 49.72 ± 0.69 |
| OOD BAcc (%) | 52.91 ± 0.29 | 52.53 ± 0.43 |
| Blind Left/Right BAcc (%) | 58.47 ± 0.35 | 58.10 ± 0.48 |
| Folded weights (decimal MB) | 83.23 | 44.66 |
| Seed 0 fitting time (s) | 61.85 | 46.17 |
| 4 s trial, batch 1 / 64 (ms) | 10.66 / 31.14 | 7.39 / 8.78 |
| 10 s trial, batch 1 / 64 (ms) | 11.33 / 65.69 | 7.73 / 9.45 |

The mean change of +0.07 pp combines seed changes of +0.84, +0.40 and −1.03 pp. This small difference gives no clear accuracy preference. Enhanced is attractive for storage and latency. Changing only the original tokenizer implementation to a fused convolution reduces the batch-64 timings to 12.71 and 12.59 ms, so implementation contributes to the measured speed difference. Retain the original LEAF in the main results for matched expert and baseline comparisons.

[Inference timings](data/details/inference-time.csv) use synthetic EEG already on one NVIDIA RTX PRO 5000 Blackwell, FP32 convolution, eager evaluation, 12 warmups and the median of 36 timed calls in rotating order. Each measurement covers the path from EEG through spectral features to logits with cached prompt embeddings. [Fit timings](data/details/training-time.csv) separate input preparation from fitting, validation and saving.

## 9. Why one optimizer step per round?

In the [LEAF development pilot](data/details/pilot.csv), a sequence of ten task updates gave 53.23% ten-task BAcc. A single update from averaged gradients gave 61.04% on the same seed-0 development setting. The source mean changed from 42.22% to 54.21%. The comparison changed the number of parameter updates as well as how tasks contributed, so it motivates the shared training convention without isolating a single cause. The source and Joint10 references both average task losses before one optimizer update.
