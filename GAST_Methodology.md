# Gauge-Aligned Subspace Transport

**Method for Sections 2–3.** GAST-Mean consolidates independently trained EEG specialists into one language-conditioned model. The central problem is that two specialists can use the same word for a class while reading evidence for it from different feature coordinates. GAST first constructs a common projection, then expresses each specialist's downstream weights in those coordinates, and finally fits the responses associated with each task description.

[Training diagram](figures/methods/training.pdf) · [Arrival sequence](figures/methods/sequential-arrivals.pdf) · [Class anchors](figures/methods/language-alignment.pdf) · [Merge diagram](figures/methods/merge-step.pdf)

## 1. Information and objective

For one backbone and training seed, let $\theta_0$ denote the source trained on five tasks. Each specialist $\theta_i$ starts from that same source and trains on its own task. At stage $k$, the merger has the source, the first $k$ specialist checkpoints, and the corresponding family instructions and candidate labels. EEG signals, trial labels, logits on calibration examples and activation statistics are unavailable to the merger. Training and evaluation use EEG. The checkpoint exchange provides no formal privacy guarantee.

The output $\theta^{(k)}$ must support all incorporated tasks with one set of weights. At inference the user supplies EEG, a task instruction and candidate labels. There is no explicit dataset identifier, although the candidate set may identify a task. Each backbone is consolidated independently. All checkpoints within a merge share architecture, parameter layout and initialization.

## 2. A classifier shared across label sets

For task $d$, let $p_d$ be the unit MPNet embedding of its first family instruction, $e_{dc}$ a unit class-name embedding and $\bar e_d$ the mean of its candidate embeddings. With $N(v)=v/\|v\|_2$, the 768-dimensional class anchor is

$$
a_{dc}=N\big(N(e_{dc}-\bar e_d)+0.35e_{dc}+0.35p_d\big).
$$

The centered term distinguishes candidates. The remaining terms preserve the label and task context. For example, Left has a different centered term when Foot and Tongue join Left and Right. Stack the anchors as rows of $H_d$. Each text-conditioned matrix $M$ generates a query or readout vector for each class through $MH_d^\top$. The head uses the queries to attend to EEG tokens and scores each candidate with its own readout. Prediction takes the largest logit.

LEAF sums a Tower attention score, a spectral attention score and a direct six-band score. CBraMod and REVE-base sum an attentive electrode score and a direct spatial score. These heads produce class-dependent features. An anchor response in this document means the output of a weight matrix on a text vector, before scoring an EEG trial.

[Anchor and LEAF definitions](../worktrees/clean-gast-dual15/experiments/gast_dual15/head.py) · [Electrode head](../worktrees/clean-gast-dual15/experiments/gast_dual15/cb_top.py) · [Prompt inventory](../worktrees/clean-gast-dual15/configs/tasks.yaml)

## 3. Construct the merged projections

Fold each trained low-rank adaptation (LoRA) into its base weight as $W+(\alpha/r_{L})B_{L}A_{L}$, where $r_L$ is the adapter rank. For any corresponding tensor, write $\Delta_i=W_i-W_0$. The default update for GAST-Mean, including the adapted top layers, is

$$
\bar\Delta=\frac{1}{k+1}\sum_{i=1}^k\Delta_i,
\qquad W_m=W_0+\bar\Delta.
$$

The source contributes once. Three operations override this rule at selected interfaces. Their symbols match [Table 2](GAST_Factorial.md).

### P. Protect directions used by the source

For a projection $W_0\in\mathbb R^{h\times d}$, construct a matrix $R_0$ with $h$ rows. Its columns are source readout responses to source class anchors, partitioned into blocks of width $h$, or the columns of the transposed source key and value weights. Let $U_r$ contain its leading left singular vectors and $P=U_rU_r^\top$. Use

$$
W_m=W_0+P\bar\Delta+\gamma(I-P)D_{\mathrm{TSV}}.
$$

The conservative average acts in the selected source span. The complementary term retains directions from the individual task updates. Protection still permits changes in the source span. The complement is orthogonal to the selected directions only.

| Projection | Width $h$ | Source span | Rank $r$ | Scale $\gamma$ | Downstream weights aligned |
|---|---:|---|---:|---:|---|
| LEAF spectral | 96 | Band and spectral readout responses | 16 | 0.55 | Spectral keys, values and six direct band blocks |
| LEAF Tower tokens | 128 | Keys and values | 24 | 0.55 | Tower keys and values |
| CBraMod and REVE spatial | 32 | Spatial readout responses | 12 | 0.60 | 65 direct electrode blocks |
| CBraMod and REVE tokens | 128 | Keys and values | 24 | 0.60 | Token keys and values |

To form the task singular vector (TSV) update $D_{\mathrm{TSV}}$, decompose each nonzero update by SVD. Retain the smallest rank reaching 95% of squared singular-value mass, capped at $\max(1,\lfloor\min(h,d)/k\rfloor)$. Concatenate the retained left bases, singular values and right bases across specialists. Replace each concatenated basis with its thin polar factor and reconstruct using the retained singular values. For one specialist, use its full update. A collection of zero updates contributes zero.

### T. Transport weights that consume a changed projection

Consider one downstream score $v_i^\top B_i x$. Here $A=W_m/\|W_m\|_F$ and $B_i=W_i/\|W_i\|_F$ are the normalized merged and original projections. A vector $T_i v_i$ applied to $Ax$ gives the original score for every $x$ if $A^\top T_i v_i=B_i^\top v_i$. Fit all linear directions together, including a separate map for the source.

$$
\begin{aligned}
T_i&=\arg\min_T\|A^\top T-B_i^\top\|_F^2+\lambda\|T\|_F^2,\\
(AA^\top+\lambda I)T_i&=AB_i^\top,
\qquad \lambda=0.02\,\mathrm{tr}(AA^\top)/h.
\end{aligned}
$$

The second line follows by setting the derivative to zero. In the unregularized normalized linear model, exact recovery for every downstream vector is possible when the row space of $B_i$ lies in that of $A$. The fitted ridge map trades residual error for stability. Biases, normalization, attention and differences in upstream features limit the extension of this argument to the whole network.

- For attention, right-multiply the key and value weight matrices by $T_i^\top$, then average the aligned matrices including the source. Keep the packed query slice under ordinary averaging.
- For direct readouts, left-multiply each eligible response block by $T_i$ before the semantic fit. The direct paths include layer normalization, so this is an approximation. Apply no such map to nonlinear variance channels.

### S. Fit semantic responses

Stack the $H_d$ for the five source tasks and the arrived tasks into $H$. For a text-conditioned head weight $M$, let $i(d)=0$ for source tasks and use the corresponding specialist otherwise. Let $L_d$ implement the direct block maps above and the identity elsewhere. Form the task targets and stack them by row.

$$
Y_d=\left[L_d(M_{i(d)}H_d^\top)-M_0H_d^\top\right]^\top,
\qquad Y=\operatorname{stack}_d Y_d.
$$

Fit a residual matrix $D$ by minimizing $\|HD^\top-Y\|_F^2+0.1\|D\|_F^2$. The equivalent linear-kernel ridge solution solves a system indexed by task–class pairs.

$$
(HH^\top+0.1I)C=Y,\qquad M_m=M_0+C^\top H.
$$

The source contributes one constraint per source class. Its target is zero for an unchanged response. A transported source block can have a nonzero target because the reference remains the original source weight. Repeated or similar anchors couple the fitted responses, so conflicting specialist requests need not be satisfied exactly. The inputs to this solve come entirely from text vectors and checkpoint weights.

**Example.** At the endpoint, 17 source and 14 arrival task–class pairs give $H$ shape $31\times768$. The Gram system is $31\times31$ regardless of backbone width. OpenBMI and Cho2017 list the hand classes in opposite orders. Their Motor instructions and label sets are the same, so their Left anchors coincide even though the class indices differ. Both rows remain in the fit. Ridge regularization keeps the system invertible even with repeated anchors.

## 4. One consolidation stage

1. Return the source at $k=0$. Otherwise sort the arrived specialists by task name for deterministic reduction.
2. Average folded top weights and ordinary parameters. Construct each protected bottleneck using P.
3. Compute T for the source and each specialist. Average transported keys and values and retain the maps for direct readout blocks.
4. Apply S to every two-dimensional head weight whose input width is 768. Assemble the folded model and its prompt bank.
5. At the next arrival, rebuild from the source and all available specialists. Deployment uses one forward pass. The merger retains access to earlier checkpoints.

Reversing input enumeration for the same complete set gave identical weights in the release checks. Different arrival orders can produce different intermediate sets and scores. The procedure does not establish constant storage at the merger or invariant trajectories.

[Merge implementation](../worktrees/clean-gast-dual15/experiments/gast_dual15/integration.py) · [Relation matrices](../worktrees/clean-gast-dual15/experiments/gast_dual15/relations.py) · [REVE integration](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/pipeline.py) · [Experimental setup](GAST_Experiments.md) · [Design decisions](GAST_Design_Discussion.md)
