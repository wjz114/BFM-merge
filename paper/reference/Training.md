# Training, evaluation and hyperparameters

[Writing index](../README.md) · [Forward pass and shapes](Architecture.md) · [Consolidation equations](../SEAM_Methodology.md) · [Validation histories](../data/details/training-progress.csv)

## 1. Fix the population before training

Use [datasets.csv](../data/details/datasets.csv) for the exact candidate order, partitions, prompt family and timing. The order of labels is part of the target definition. For example, the first class is Right in MI_OpenBMI and Left in MI_Cho2017. The [prompt table](../data/details/prompts.csv) marks the first instruction in each family as the training and primary evaluation prompt. The class names and family instructions are embedded separately. All methods within a run use the same frozen text bank.

- Flat HDF5 files supply training, validation and test arrays directly. The three SEED splits are within-person. ADHD follows the predefined split.
- For grouped files, take the first $n$ people in file order as the development pool. The remaining people form the final cohort. The values of $n$ are 42 for both OpenBMI tasks, 40 for Cho2017, 7 for IV-2a, 11 for Upperlimb, 32 for Workload, 10 for HighGamma, 80 for PhysioNet, 20 for ShanghaiU and 22 for Shin2017A. After filtering, validation uses pooled zero-based indices divisible by five. Training uses the remaining indices on trainable tasks. The offset carries across people.
- Weibo uses five development and five final participants, with all corresponding rows. OOD tasks never train the source, specialists or Joint10. HighGamma excludes Foot in the main evaluation. HighGamma3 reuses those recordings for a separate three-class experiment. The [split fingerprints](../data/details/splits.csv) allow a row-order check without disclosing participant IDs.
- The ten integrated datasets supply 38,405 final trials. The five OOD datasets supply 10,789. Blind Left/Right reuses eligible trials from eight datasets, matches native indices by class embedding, maps Left to 0 and Right to 1, and scores only the two supplied classes.

## 2. What is optimized

For each backbone, repeat the entire procedure for training seeds 0, 1 and 2. Reset PyTorch and the NumPy default generator to the training seed at each fit. The same partitions are used across seeds. The source and Joint10 start from the pretrained model. Each specialist restores the **same selected, folded source for its seed** and initializes fresh low-rank factors. Arrival order affects the available set during evaluation. A later specialist never trains from a previous merge.

| Role | Tasks per step | Examples per optimizer step | Adapter rank / alpha | Adapter LR | Head LR | Draws per fit |
|---|---:|---:|---:|---:|---:|---:|
| Source | 5 | 240 | 16 / 16 | 0.0005 | 0.0005 | 92,160 |
| Each independent specialist | 1 | 48 | 16 / 16 | 0.0003 | 0.0005 | 18,432 |
| Joint10 reference | 10 | 480 | 32 / 32 | 0.0005 | 0.0005 | 184,320 |

For task $d$ at step $r=1,\ldots,384$, construct class indices $(j+r)\bmod K_d$ for $j=0,\ldots,47$. Sample with replacement from each class pool according to its count, then shuffle the 48 examples. In a five-class task, the three extra draws rotate. A single optimizer update accumulates gradients across the $m$ tasks in the fit. With one-hot target $y$ and raw logits $z$, the training objective is

$$
\mathcal L=\frac1m\sum_{d=1}^m\frac{1}{48K_d}
\sum_{b=1}^{48}\sum_{c=1}^{K_d}
\left[\operatorname{softplus}(z_{dbc})-y_{dbc}z_{dbc}\right].
$$

The implementation calls binary cross-entropy with logits, takes the mean over examples and classes, divides by $m$ and backpropagates once per task. Each task gets the same weight regardless of size. At inference, the class with the largest logit wins. Balanced accuracy measures performance and selects checkpoints.

| Setting | Value |
|---|---|
| Optimizer | AdamW, constant rates above, weight decay 0.01 in each group, default betas (0.9, 0.999), epsilon $10^{-8}$, AMSGrad off |
| Update policy | 384 steps, reset gradients before each step, no LR schedule, warmup or gradient clipping |
| LoRA | $W_{\rm eff}=W+(\alpha/r)BA$ with $\alpha/r=1$, Kaiming uniform $A$ with $a=\sqrt5$, zero $B$, no adapter dropout. Base weights fixed. Head trainable. [Tensor inventory](../data/details/tensor-inventory.csv) gives every adapted shape. |
| Adapted transformer dropout | LEAF and CBraMod use 0.1 on attention probabilities, attention output, FFN hidden activation and FFN output during training. REVE top uses zero. All are off at inference. |
| Validation | Native BAcc for the fit's own tasks at 96, 192, 384. Select the largest equal-task mean, replacing only on strict improvement. Ties keep the earliest step. |
| Saved output | Effective adapted weights folded into full matrices and the trained head. The [chosen SHA-256](../data/details/training-progress.csv) fingerprints the selected patch. A row for an unselected step records validation only. |
| Prefix | Frozen in evaluation mode. Read 64 trials at a time for LEAF and CBraMod. REVE uses 48 for signals longer than 1,000 samples and 64 otherwise. Cache intermediate neural representations in FP16. |
| Arithmetic | LEAF top in FP32, CBraMod and REVE use CUDA BF16 autocast for the transformer path. Float head computations. Native evaluation uses chunks of 96 trials in the main engine. |
| Equivalence check | LEAF and CBraMod zero-update adapter check uses a synthetic $3\times65\times800$ tensor, seed 593, maximum absolute error below $10^{-4}$ against the backbone in evaluation mode. REVE uses a $2\times65\times4\times512$ hidden tensor with the same seed and tolerance. |

**Validation coverage.** The 63 main fits comprise three backbones × three seeds × seven roles. The [per-task file](../data/details/training-tasks.csv) also contains the separate LEAF case, depth studies, enhanced model and timing rerun. Training steps, merge stages, and seeds are three different axes. The archive contains three validation snapshots per fit. It cannot establish a continuous training-loss curve.

## 3. Merge settings and controls

The [methodology](../SEAM_Methodology.md) defines each matrix orientation, target and solve. This table gives the values needed to reproduce the operators. Only the source and available checkpoints, frozen text bank, prompts and class lists enter the main merge. The prefix is shared and unchanged. Each stage is recomputed from the source and the original specialists available at that point.

| Operator | Values and scope |
|---|---|
| Anchors | 768 dimensions. Unit centered label direction plus 0.35 times the unit class vector and 0.35 times the unit instruction, normalized again. All rows retained, including duplicates. |
| Ordinary tensors | Source plus sum of expert deltas divided by $k+1$. The primary method averages folded top weights. Stage zero returns the source unchanged. |
| P, source subspace | Leading left singular vectors of the source span. LEAF spectral 16 of 96, LEAF token 24 of 128, both scales 0.55. CBraMod and REVE spatial 12 of 32 and token 24 of 128, both scales 0.60. |
| P, complement | Keep enough singular values to cover 95% squared energy per update up to $\max(1,\lfloor\min(h,d)/k\rfloor)$. Skip zero matrices. Use polar factors for concatenated singular bases. A single update passes through the TSV operator intact. |
| T, transport | Normalize each projection by its Frobenius norm with floor $10^{-12}$. Regularizer is 0.02 times the mean Gram diagonal. Transform keys, values and the indicated direct readout blocks. Queries retain their original input basis. |
| S, semantic regression | Linear kernel ridge with penalty 0.1. The number of task–class rows grows from 17 to 31. The endpoint has 29 distinct rows. [Matrix sizes](../data/details/anchor-steps.csv) include regularized condition numbers. |
| S/P/T factorial | Each bit turns on the corresponding operation in that order. 000 is uniform mean. 100 is semantic KRR alone. 110 omits transport. 111 is SEAM. All eight share the trained language-conditioned heads. |
| Internal top-weight alternative | Apply TSV to adapted top matrices with gain 0.50 for LEAF or 0.40 for CBraMod and REVE. Keep the remaining operators. |
| Internal blockwise alternative | Divide the sum of head deltas for 768-input text matrices by $\sqrt{k+1}$ and other sums by $k+1$. |

**Relation controls.** Hold the within-task Gram geometry fixed with matrix square roots and inverse square roots, flooring eigenvalues at $10^{-7}$. The task ID control places each task in disjoint coordinates at offset $8i$. The shuffle control permutes whitened rows using seed $441+i$ and rotates by one if the permutation is identical. The manual control uses a QR-orthogonalized vocabulary with seed 880. Positive maps to Happy and Negative to the normalized sum of Sad, Fear and Disgust. Recolor rows with the local Gram root. These controls change the relations presented to the merger. The trained EEG features remain the same.

**Covariance alternative.** This supplementary experiment also exchanges activation summaries. For each role, use seed $1009s+17$, up to 512 training trials per task, batches of 128 and at most 2,048 evenly spaced flattened rows per collection call. Keep the leading 32 centered covariance directions. Top updates use shrinkage 0.10, source weight 1.5 and prior regularization 0.12. Transport uses pooled covariance with shrinkage 0.15 and ridge 0.02 for attention. Direct readouts behind LayerNorm use the isotropic operator. This variant has a different information budget.

## 4. Comparison settings

These are the settings of the recorded experiments. Keep the comparison to the six standalone mergers and disclose the shared-head adaptations. The earlier development sweeps are historical diagnostics. No external method in the main table uses our semantic regression. The original benchmark fixed several gains locally, so avoid claiming every setting is an official default.

| Method | Recorded operation |
|---|---|
| Task Arithmetic | Add the summed deltas at gain 0.35 for LEAF and 0.30 for CBraMod and REVE. |
| TIES | Flatten each tensor per expert. Keep the largest 50% by magnitude including threshold ties, elect the sign by the trimmed sum, average nonzero agreeing entries and multiply by 0.7. |
| DARE-TIES | First drop entries with probability 0.5 and double retained values. The generator seed is the first eight SHA-256 bytes of the task name, vertical bar and tensor key, interpreted little-endian. Apply TIES. |
| TSV-Global | Use the per-expert dimensional cap above, full energy budget and unit gain on matrices. Average expert deltas on nonmatrices. |
| WUDI | Unit gain, summed update initialization, 300 Adam steps at $10^{-5}$ with analytic gradient on eligible top and shared head linear maps. |
| JNSP | Unit gain, rank 16, minimum matrix dimension 64, SVD basis of the peer union. |
| WUDI and JNSP interface | Apply the operator to eligible shared classifier matrices. Keep other weights at source. The recorded setting is an EEG adaptation. |

**Bank references.** The six-member bank contains source and five specialists. The ensemble averages raw logits. Three per-trial routers compute sigmoid scores and choose the member with the largest maximum, largest first–second gap or smallest normalized entropy. For entropy, divide scores by their sum with floor $10^{-8}$ and divide Shannon entropy by $\log(\max(2,K))$. The prompt router averages each query anchor's best cosine against a member's training anchors. It replaces the current member only if the improvement exceeds $10^{-7}$, with source first. The oracle selects the task's expert for native arrivals and the source otherwise, including blind evaluations. Joint10 sees all ten training sets. Keep these access and storage differences explicit.

## 5. Other experiments

- The LEAF depth diagnostic uses a different 160-wide neural readout. Frozen trains the head, Top adds rank-16 adapters, Tokenizer also updates tokenizer parameters at LR 0.001 for the source and 0.0005 for specialists. The tokenizer's batch-normalization running statistics stay frozen. The [depth table](../data/details/depth.csv) reports average specialist BAcc, merged arrival BAcc and their per-seed ratio in percent.
- The [encoder substitution](../data/details/enhanced.csv) fits a single causal LEAF tower and the spectral head under the same task protocol. It has its own checkpoint set. The timing comparison includes an original dual-tower rerun and a fused dual implementation. Retain the original dual tower for matched baseline comparisons.
- The [Foot diagnostic](../data/details/foot.csv) merges IV-2a and a three-class version of HighGamma separately from the main study. Foot bias is predicted Foot frequency minus true Foot frequency. The pair score is the arithmetic mean of the two balanced accuracies.
- For uncertainty, see [participant analysis](../SEAM_Experiments.md#8-robustness-and-statistical-scope) and [factorial contrasts](../SEAM_Factorial.md). Keep seed SD, participant intervals and run-level validation separate.
