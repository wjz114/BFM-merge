# Why consolidate EEG specialists?

[Outline](SEAM_ICML_Outline.md) · [Design decisions](SEAM_Design_Discussion.md) · [Methods](SEAM_Methodology.md) · [Numbers and figures](SEAM_Experiments.md)

## Opening for the paper or a talk

Imagine an EEG model trained to recognize imagined movements of the left and right hands. A collaborator shares a checkpoint that also distinguishes imagined foot and tongue movements. Another group shares a workload classifier. We would like to deploy a single model that can answer each question. The groups can share the weights and describe the classes, while the original recordings stay at their training sites. What information in a checkpoint tells us how to combine these skills?

Start with a concrete ambiguity. The first output means **Right** in MI_OpenBMI, **Left** in MI_Cho2017 and **Left** among four options in IV-2a. A task prompt and a list of class names specify the question. The model still has to recognize the evidence for each answer after its internal projections have changed. That is the problem addressed by SEAM.

## The technical argument in one example

Suppose an expert represents two features as $u=(2,5)$ and reads them with $w=(1,0)$. Its score is 2. If the merged projection produces $(5,2)$ for the same example, reusing the expert weights gives 5. Transporting the readout to $(0,1)$ recovers 2. This illustrative permutation is exact. The actual method estimates a regularized linear map from projection matrices, with approximation error through nonlinear layers.

- **Preserve source evidence.** The source readouts reveal directions that influence predictions. Average updates conservatively there and use complementary specialist directions elsewhere. This motivates protection (P).
- **Express a specialist in the merged features.** Reconcile the coordinate systems before combining downstream keys, values and direct readouts. This motivates transport (T).
- **Specify what the head should produce.** Evaluate each checkpoint on its task–class text anchors and fit a single matrix to the resulting targets. This motivates semantic regression (S).

Explain the algorithm in **P → T → S** order. Tables use **S, P, T** as the bit order for the eight combinations. A zero S bit still uses the language-conditioned classifier. This distinction matters when interpreting the ablation.

## What the experiments establish

| Question | Evidence to show | Scope of the claim |
|---|---|---|
| Can one model absorb new tasks? | [Source and arrival scores](SEAM_Experiments.md#4-where-does-the-endpoint-gain-come-from) | Against the unmerged source, the five-arrival mean rises by 12.62–17.43 pp. Original-task means fall by 0.30–1.72 pp. |
| Does this improve over existing mergers? | [Table 1](SEAM_Experiments.md#3-table-1--fixed-size-comparisons) | On the final split, SEAM has higher ten-task mean BAcc than the six selected direct methods on all three backbones under the recorded settings. |
| Is semantic fitting doing useful work? | [All 14 classes](figures/results/semantic-class-errors.pdf) and [factorial contrasts](SEAM_Factorial.md) | For alternate instructions, average head response error falls for each class. The average S effect on ten-task BAcc is +3.54, +4.16 and +4.48 pp. These measure different outcomes. |
| Why include P and T? | [Table 2](SEAM_Factorial.md) and [trial responses](figures/results/fig5-response-geometry.pdf) | Full versus S alone improves mean arrival BAcc by 2.46, 2.14 and 2.88 pp. Report conditional effects separately. |
| Why use one model if prompts route well? | [Storage](data/storage.csv) and [bank accuracy](SEAM_Experiments.md#7-table-3--deployment-trade-offs) | Routing is more accurate here. SEAM reduces retained weight storage by 14.37–60.62% versus the estimated factorized bank. Both can use one inference pass. |

All values above concern the fixed final cohorts and training seeds 0–2. The backbone order is LEAF, CBraMod, REVE-base. The five OOD datasets and blind Left/Right evaluation are diagnostics. They have mixed outcomes. The merge requires compatible checkpoints, includes task descriptions at inference and can use the original checkpoints again as specialists arrive.

## Wording for the contribution paragraph

1. We study consolidation across heterogeneous EEG classification tasks when a merger receives a source, independent specialist checkpoints and task descriptions. We distinguish information available during adaptation, consolidation and inference.
2. We introduce SEAM, a consolidation rule that protects directions used by the source, transports specialist readouts into a shared feature system and fits their responses at text anchors. The same rule operates within each of three backbone families.
3. We evaluate acquisition and retention at each arrival, isolate the effects of the three operators in a full factorial study, and quantify the accuracy and storage costs of replacing a routed expert bank.

## Questions to expect

**Does the method depend on the LEAF spectral readout?** LEAF includes spectral summaries. CBraMod and REVE use neural features summarized over electrodes. Within each backbone all matched methods share the same experts and head. Comparisons across backbones demonstrate applicability and cannot isolate the effect of a particular readout.

**Could class names reveal which task to run?** Yes. A candidate list often identifies a specialist, which helps explain the prompt router. The blind evaluation standardizes the two candidate labels and instruction across eight datasets.

**Does the test prove general language understanding?** It tests alternate wordings from the frozen bank and relations among the benchmark's classes. The class-response plots measure generated weights. The trial plots measure EEG responses. Neither establishes open-vocabulary transfer to arbitrary new concepts.

**Is this online learning with constant storage?** The deployed model stays fixed in size. Building a later stage can require all prior specialists. Count merge-time and deployment storage separately.

**Is there a privacy guarantee?** Raw recordings are absent from the primary merge. The study provides no differential privacy or reconstruction guarantee.
