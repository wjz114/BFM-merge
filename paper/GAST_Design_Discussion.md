# Why GAST uses these components and tests

This note connects the [method](GAST_Methodology.md) to the [experimental evidence](GAST_Experiments.md). It distinguishes the motivation for each design choice from what the later measurements establish. The [research archive](../research-notes/README.md) contains the earlier proposals and development history.

## 1. Why consolidate if prompts can route to specialists?

The motivating constraint is deployment with one set of weights. A bank is a credible alternative because the instruction and candidate classes can identify the task even without a dataset ID. In the [locked comparison](data/locked-all-methods.csv), prompt routing matches the native-task oracle and beats GAST-Mean on every backbone. A bank can also make one EEG forward pass.

**Decision.** Include prompt routing in the main deployment comparison alongside the six-pass ensemble and pooled-data Joint10. The argument for consolidation is lower resident tensor storage at a measurable accuracy cost. A compact adapter bank narrows the storage gap, particularly for REVE-base. A latency claim would require measurements beyond tensor counts.

## 2. Why adapt only the final two blocks?

Independent adaptation must provide enough capacity to learn a new task while keeping representations sufficiently compatible for later merging. Freezing the earlier blocks also lets specialists reuse the same lower encoder. The [pilot study](../research-notes/EEG_Continual_Consolidation_GAST_Design_and_Seed0_Dossier_1127.md) raised the concern that early tokenizer changes would be amplified through the network.

The [three-seed LEAF depth test](../worktrees/clean-gast-dual15/experiments/gast_dual15/README.md) used a common neural head across the three depth settings. Its arrival scores are separate from the main LEAF spectral-head experiment.

| LEAF adaptation | Independent specialist mean (%) | Merged arrival mean (%) | Mean merged-to-specialist ratio (%) |
|---|---:|---:|---:|
| Head only | 49.85 | 45.69 | 91.64 |
| Head and top two blocks | 50.14 | 45.49 | 90.73 |
| Head, top two blocks and tokenizer | 60.34 | 47.53 | 78.76 |

**Decision.** Keep the registered top-two configuration across backbones. Adding the tokenizer increased specialist accuracy by 10.20 points and merged accuracy by 2.04 points. The gap widened, but absolute merged accuracy improved. These results support a discussion of how much specialist improvement survives consolidation. They do not establish an optimal adaptation depth.

## 3. Why fit semantic responses instead of averaging text weights?

A classifier trained on two hand classes and one trained on four movement classes need to respond to different sets of queries. Weight averaging gives the same coefficient to every checkpoint even where a specialist never trained on the requested label set. Semantic regression asks each checkpoint for the responses it learned at its own class anchors. Shared or similar anchors then couple related tasks in the linear kernel.

Two controls answer distinct questions.

- **Does the fit help?** In the [factorial study](GAST_Factorial.md), switching on semantic regression adds 3.54, 4.16 and 4.48 pp on average over the other two switches. Every cell retains the language-conditioned classifier. This tests the fitting rule.
- **Do cross-task relations matter?** The [relation controls](../worktrees/clean-gast-dual15/experiments/gast_dual15/relations.py) hold the anchors used to extract and synthesize responses fixed. They change the relationship matrix used in the solve. The task-ID control removes cross-task similarities, the shuffle control disrupts class correspondence, and the manual control encodes selected label relationships.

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

## 5. Why keep GAST-Mean as the primary configuration?

The [original protocol](../worktrees/clean-gast-dual15/experiments/gast_dual15/PROTOCOL.md) specifies averaging folded top weights as the primary rule. GAST-TSV changes how those weights are combined. GAST-Mean already uses task singular vectors inside the protected bottleneck update. The [covariance extension](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/PROTOCOL.md) adds rank-32 activation summaries from training EEG and changes both top-layer merging and selected transport maps.

| Variant | Merge input beyond checkpoints and text | LEAF | CBraMod | REVE-base |
|---|---|---:|---:|---:|
| GAST-Mean | None | 54.77 | 45.09 | 59.05 |
| GAST-TSV | None | 54.77 | 45.59 | 59.08 |
| GAST-Cov | Activation summaries | 54.71 | 46.08 | 59.03 |

**Decision.** Keep one primary configuration across backbones. Report [both variants](data/locked-all-methods.csv) in the supplement, including GAST-Cov's higher CBraMod score. Selecting the highest final score per backbone would turn the test set into a selection criterion. The covariance comparison also changes what information the merger receives.

## 6. Which comparisons answer the paper's questions?

| Question | Comparison | Interpretation |
|---|---|---|
| Did incorporation help? | GAST versus the same unmerged source, separately on arrivals and original tasks | Acquisition and the cost to existing tasks |
| How competitive is one checkpoint? | Direct published merging methods at fixed settings, including WUDI and JNSP with the shared EEG interface disclosed | Matched comparison within the tested settings |
| Which operation matters? | All eight combinations of S, P and T, including semantic KRR alone | Internal module effects and interactions |
| Does the model benefit before an expert arrives? | Unseen tasks versus the same-seed source at each prefix | Forward transfer, with all three aggregate intervals crossing zero |
| Is a single checkpoint worthwhile? | Prompt bank, ensemble and Joint10 with storage and data access reported | Deployment trade-offs under different resource assumptions |

Earlier gain searches and external methods combined with semantic KRR are excluded from the published-method comparison. The [additional final tests](../worktrees/clean-gast-dual15/experiments/baselines15/FINAL.md) use direct, unit-gain operators. Historical splits and the small final cohorts limit generalization beyond this benchmark.

## 7. Which visual evidence belongs in the manuscript?

For the semantic fit, use the [14-class figure](figures/results/semantic-class-errors.pdf). Each class has its own line, so readers can compare errors directly across tasks with two, three or four candidates. The remaining gap on each line is the full-dimensional relative error. The arrangement of the lines does not encode similarities between classes.

The [supplementary triangles](figures/results/semantic-alignment.pdf) show both three-class arrivals. Their three canonical specialist targets define a plane. Two targets define a line, and four can require three dimensions. The class counts come from the datasets. A projected point can lie close to a target while missing it in other dimensions. The [EEG check](data/semantic-alignment.csv) tests rewording while keeping the candidate labels fixed, so it cannot establish transfer to unseen class names.

Table 2 quantifies average module effects. Figure 3 tracks performance as specialists arrive. [Figure 4](figures/results/fig4-expert-recovery.pdf) connects the actual language kernel to the question of which specialist decisions survive consolidation. The paired comparison of cells 000 and 100 isolates the semantic fit while holding the merged encoder fixed. The full model adds protection and transport together. The all-trial gap in panel (c) complements the conditional recovery measure in panel (b). The [relation controls](data/locked-all-methods.csv) in Section 3 test the choice of kernel separately.

[Figure 5](figures/results/fig5-response-geometry.pdf) compares the same trial across two models. Two distributions can overlap even when the models respond to different trials. Pairing the true-class margins makes that distinction visible. A normalized scale prevents high-logit models from dominating the shared plot. We pool backbones for display and retain every task, backbone and seed in the [checks](data/fig5-response-checks.csv). Agreement includes mistakes, so interpret it alongside Figure 4 and native balanced accuracy.

The [three-page supplement](figures/results/arrival-response-maps.pdf) uses all candidate scores and places empirical specialist class centers after projection. The [ten-task feature maps](figures/results/umap-tasks.pdf) average across all candidate queries. Both approaches avoid selecting an intermediate feature with the answer label.

If only one analysis figure fits after Figure 3, prioritize the alternate-instruction comparison for the semantic mechanism and retain the trial analysis in the supplement. Cells 011 and 111 isolate semantic regression with protection and transport enabled. Cells 000 and 100 do so under the simpler averaging rule.
