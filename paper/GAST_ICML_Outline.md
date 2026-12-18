# Consolidating Heterogeneous EEG Experts Through Semantic Alignment and Subspace Transport

*ICML paper outline · Working title · 15 December 2026*

[Methodology](GAST_Methodology.md) · [Experimental evidence](GAST_Experiments.md) · [Design rationale](GAST_Design_Discussion.md) · [Ablation](GAST_Factorial.md)

**Central question.** Can a single EEG model absorb specialists trained on different tasks when the merger receives only their checkpoints and task descriptions?

**Key claim.** Across three EEG backbones, Gauge-Aligned Subspace Transport (GAST) achieves higher ten-task balanced accuracy than the six direct mergers evaluated under the reported settings. Relative to the unmerged source, it improves acquisition on all five arrivals on each backbone while reducing mean accuracy on the original tasks. The method requires one deployed model and one inference pass per trial.

**Argument.** Start with a concrete conflict between specialists. Show why a shared label vocabulary solves only part of it. Derive how to reconcile the internal features that downstream layers read. Test whether this improves new-task acquisition, then quantify what the model gives up in retention, accuracy relative to a routed bank, and storage during consolidation.

## Abstract plan

Use four sentences. Introduce the constraint on exchanging raw EEG. Identify the mismatch between shared class meanings and independently learned internal representations. Summarize how GAST combines semantic fitting, protected subspaces and transport. Close with the change relative to the unmerged source on the locked final split: across LEAF, CBraMod and REVE-base, GAST raises balanced accuracy on the five newly incorporated tasks by 12.62–17.43 percentage points, while the average drop on the five original tasks stays between 0.30 and 1.72 percentage points. The per-backbone changes are LEAF +16.95 / −1.72, CBraMod +12.62 / −1.12 and REVE-base +17.43 / −0.30. This comparison is against the unmerged source, separate from the gains over semantic kernel ridge regression.

## 1. Introduction

- **Opening example.** A motor imagery model can distinguish left from right. A new specialist adds foot and tongue imagery, while another predicts workload. Their learned parameters share an initialization, yet the candidate labels and the features used to distinguish them differ.
- **Why the problem matters.** Joint training requires access to all training sets. A prompt can often select the right specialist in one pass, but a routing system must retain its specialist bank. This motivates a single deployable model when storage or model management is constrained.
- **Technical hypothesis.** A classifier can retain the meaning of a class while losing the coordinates in which it learned to recognize that class. An effective merge should address both.
- **Contribution statements**
  1. We formulate checkpoint-only consolidation across heterogeneous EEG tasks with a shared language-conditioned classifier and explicit accounting of the information available at merge time and inference.
  2. We introduce GAST, which protects directions used by the source readout and maps specialist readouts and attention weights into the merged feature coordinates.
  3. We separate acquisition, retention and transfer across three backbones, ten integrated tasks and five additional motor datasets, and quantify the tradeoff between a consolidated model and a routed expert bank.

*Figure 1* should show the source, independent specialists, information exchanged at merge time and inference with one set of weights. Show the task prompt and candidate labels entering the model.

## 2. Related work and problem setting

### 2.1 Where existing methods apply

Group related work by the assumption each method makes. Cover task-vector merging and interference removal, representation alignment, language-conditioned EEG models and continual merging. Explain how a shared semantic classifier changes the task-specific-head setting used by [WUDI](https://arxiv.org/abs/2503.08099) and [JNSP](https://arxiv.org/abs/2611.17103). Distinguish cross-task integration from merging subject-specific models for one task.

### 2.2 Access and objective

Define a five-task source model and five specialists trained separately from it. At stage k, the merger may revisit the source and all k arrived checkpoints. It receives task descriptions and candidate class names. No EEG examples or fitted activation statistics enter GAST-Mean. Inference receives a task prompt and candidate labels without an explicit dataset ID.

Define the primary endpoint as the equal-task mean of within-task balanced accuracy after all arrivals. Split the endpoint into five source and five arrival tasks. Use change relative to the unmerged source to quantify forgetting. An improvement relative to a competing merger answers a different question.

## 3. Method

### 3.1 Give different label sets a common interface

The class anchors combine a family instruction, class names and their position relative to the other candidates. For each text-conditioned matrix, kernel ridge regression fits changes in expert responses at these anchors. The source anchors constrain the solution on existing tasks. Introduce ordinary averaging plus this solve as the internal semantic regression control.

### 3.2 Protect the directions the source uses

Extract the leading left singular vectors of source readout responses or attention key and value weights. In their span, use the conservative average of the source and experts. In the complement, combine specialist updates using task singular vectors. Clarify that the protection applies to selected bottlenecks and gives no general guarantee against forgetting.

### 3.3 Transport downstream weights to the merged coordinates

For normalized merged projection A and specialist projection B, find T minimizing ‖AᵀT − Bᵀ‖²_F + λ‖T‖²_F. Derive the ridge solution and illustrate why a downstream linear readout changes when the projection changes. Apply the map to attention keys and values and eligible linear readout responses before the semantic solve. Explain the approximation for normalized features and why nonlinear variance channels stay unchanged.

*Figure 2* should follow one specialist through a changed bottleneck. Draw the original and transported linear responses to the same input. State the assumptions under which exact linear recovery is possible.

### 3.4 Assemble the deployed model

Fold the top-layer LoRA updates and average them in GAST-Mean. Give pseudocode for rebuilding a stage from the checkpoint set. Separate deployed tensor bytes from checkpoint storage and computation at the merger. Explain why sorting the expert set yields equal endpoints across permutations while different intermediate task sets can change the trajectory.

## 4. Experimental design

- **Data and models.** Use LEAF, CBraMod and REVE-base with seeds 0, 1 and 2. Document the frozen layers, head differences, specialist training and Joint10's larger LoRA rank. Identify the three SEED trial splits and the small held-out cohorts.
- **Comparisons.** Group fixed-size mergers, routed banks and pooled-data Joint10 by access and inference costs. Include a prompt-based router. Display development-only comparisons separately from locked evaluation.
- **Uncertainty.** Report training-seed SD and post hoc paired participant intervals separately. Explain clustering for shared OpenBMI participants, the 118 known clusters, multiple-comparison families and historical reuse of test partitions.

## 5. Results in the order readers need them

### 5.1 Does the merged model acquire the new tasks?

*Table 1* should compare GAST with selected published methods under their original settings on matched splits. State the selection rationale, source implementation and fixed hyperparameters. Exclude gain searches and hybrid methods. The [additional final tests](data/wudi-jnsp-final.csv) use WUDI and JNSP at unit gain with the shared EEG classifier. Report this adaptation explicitly. GAST-Mean scores higher on the ten-task endpoint across all three backbones. Keep development sweeps separate.

**Internal comparison.** Against semantic KRR, GAST-Mean gains 1.50, 1.24 and 1.07 percentage points overall on LEAF, CBraMod and REVE-base. Arrival gains are larger at 2.46, 2.14 and 2.88 points. The source-task differences are +0.54, +0.35 and −0.73 points.

### 5.2 Which component accounts for the improvement?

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

See the [paired contrasts](GAST_Factorial.md#effects-on-ten-task-balanced-accuracy) for uncertainty and interactions.

**What does semantic regression preserve?** Place the [14-class figure](figures/results/semantic-class-errors.pdf) beside Table 2. Follow one class from the gray dot to the teal dot. A shorter gap to its star means the merged response more closely matches the specialist. Compare Foot and Left on IV-2a to illustrate variation across classes. Follow with the [full-dimensional errors and EEG results](data/semantic-alignment.csv) across all five arrivals. Reserve the [three-class projections](figures/results/semantic-alignment.pdf) for the supplement.

### 5.3 What happens between arrivals?

[Figure 3](figures/results/fig3-continual-merging.pdf) tracks the fixed ten tasks, the original five tasks and all incorporated tasks to date. The [supplement](figures/results/fig3-transfer.pdf) shows the newest arrival and forward and backward transfer. Report the canonical order. All three forward-transfer intervals include zero. Discuss why integrating a specialist can help its own task without improving unseen tasks.

### 5.4 Which specialist corrections survive merging?

[Figure 4](figures/results/fig4-expert-recovery.pdf) links the class anchors from Section 3.1 to a paired trial analysis. Relative to uniform averaging, semantic regression retains more expert corrections on all five arrivals across all three backbones in the three-seed mean. Full GAST closes 58.8–83.6% of the source-to-specialist balanced accuracy gap across backbones. Use the [paired counts](data/fig4-expert-recovery.csv) for the trial analysis.

[Figure 5](figures/results/fig5-response-geometry.pdf) asks whether the same EEG trials produce similar decision margins in a specialist and the merged checkpoint. Start with the compressed margins on Upper Limb and Workload under uniform averaging. Show how semantic regression restores the diagonal pattern, then quantify the full model's 26.3% lower mean absolute margin discrepancy relative to uniform averaging. [Top-class agreement](data/fig5-response-checks.csv) rises in all 15 task–backbone pairs in the three-seed mean. Include the [five-task response distributions for each backbone](figures/results/arrival-response-maps.pdf) in the appendix.

### 5.5 When is a single model worth deploying?

*Table 3* should compare accuracy, passes and tensor bytes against prompt routing, ensembles and Joint10. The prompt router matches the native-task oracle and outperforms GAST-Mean on all three backbones. Report compact-bank storage estimates separately from measured execution costs. Explain how frequently shared prompts or ambiguous class sets could change the comparison.

### 5.6 Where does the method fail?

Use the execution versus imagery example to show how the same word, “Foot,” can refer to different physiological conditions. Report the mixed motor-domain and blind left/right results. Show sensitivity to excluding within-subject SEED tasks and to excluding cohorts with fewer than five test participants.

## 6. Discussion and conclusion

**Closing sentence.** A shared semantic interface lets heterogeneous EEG experts express their predictions in one model, and aligning the features behind that interface improves acquisition on this benchmark. Preserving every source capability and transferring to unfamiliar protocols remain open problems.

Discuss reliance on common initialization, stored expert checkpoints, informative prompts and limited subject counts. State that exchanging weights alone provides no formal privacy guarantee. Describe fresh subject-disjoint replication as the next test of external validity.

## Appendix and evidence map

Use the [ten-task feature maps](figures/results/umap-tasks.pdf) to show where source and arrival datasets overlap before the classifier scores its candidates. Trace the three SEED datasets across backbones and compare the two OpenBMI tasks.

Include split manifests, class order, prompts, per-task results, selection budgets, proofs and numerical tests. Separate the covariance-sketch extension and locally trained auxiliary readouts by their extra data requirements. Keep test-selected configurations exploratory.

- [Locked three-backbone results](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/README.md) and [participant analysis](../worktrees/clean-gast-dual15/experiments/subject_stats15/README.md)
- [Source and arrival sensitivity](data/sensitivity.csv) and [compact-bank estimates](data/storage.csv)
- [Additional final baseline protocol](../worktrees/clean-gast-dual15/experiments/baselines15/FINAL.md) and [stage evaluations](../worktrees/clean-gast-dual15/experiments/baselines15/STAGES.md)
