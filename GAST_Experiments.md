# GAST experiments and results

**Evidence for Sections 4–5.** The main test asks whether a single folded checkpoint can acquire five new tasks while retaining the five tasks of its source. GAST-Mean improves the five-arrival mean by 12.62–17.43 percentage points over the unmerged source. The five-source mean drops by 0.30–1.72 points. The endpoint advantage over selected direct mergers holds across all three backbones. A bank that selects specialists by prompt remains more accurate.

## 1. Experimental population

The first five datasets define the source. The next five arrive in the listed order. Five additional motor datasets test out-of-distribution (OOD) performance.

The [original release](../worktrees/clean-gast-dual15/experiments/gast_dual15/PROTOCOL.md) covers LEAF and CBraMod. The [extension](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/PROTOCOL.md) adds REVE-base, covariance sketches and routing. Use the final results at revision `9ce5278`. The subsequent WUDI, JNSP, participant and factorial studies reuse the same final partitions. Historical experiments had already evaluated these cohorts. None of these supplements constitutes an independent replication.

| Role | Dataset | Classes | Final participants | Final trials |
|---|---|---:|---:|---:|
| Source | `MI_OpenBMI` | 2 | 12 | 4,800 |
| Source | `MI_Cho2017` | 2 | 9 | 1,800 |
| Source | `EMO_SEED_4_seg4` | 4 | 15 | 6,210 |
| Source | `EMO_SEED_5_seg4` | 5 | 16 | 9,984 |
| Source | `SSVEP_OpenBMI` | 4 | 12 | 4,800 |
| Arrival 1 | `MI_BCIC_IV2a` | 4 | 2 | 1,152 |
| Arrival 2 | `MI_BCIC_Upperlimb` | 3 | 4 | 1,200 |
| Arrival 3 | `EMO_SEED_3_seg4` | 3 | 15 | 7,620 |
| Arrival 4 | `Workload` | 2 | 4 | 240 |
| Arrival 5 | `ADHD_AliMotie` | 2 | 41 | 599 |
| OOD | `MI_HighGamma` | 2 | 4 | 2,040 |
| OOD | `MI_PhysioNet` | 2 | 29 | 5,262 |
| OOD | `MI_ShanghaiU` | 2 | 5 | 2,347 |
| OOD | `MI_Shin2017A` | 2 | 6 | 360 |
| OOD | `MI_Weibo2014` | 2 | 5 | 780 |

These 15 native evaluations contain 49,194 trials per seed and backbone. Participant counts are per dataset. The two OpenBMI tasks share identities. SEED-3, SEED-4 and SEED-5 use within-person trial splits. ADHD uses the predefined partitions. For datasets stored by participant, the main study uses held-out participants for final testing. The OOD datasets supply no training records. The main HighGamma evaluation excludes Foot. The separate three-class case below changes this condition.

**Blind Left/Right.** Restrict the two source motor imagery datasets, IV-2a and all five OOD datasets to eligible hand trials. Use the same Motor instruction and ordered Left/Right options, remapping labels by name. The eight evaluations overlap the native datasets. They do not add eight independent cohorts.

[Partition code](../worktrees/clean-gast-dual15/experiments/gast_dual15/data.py) · [Ordered row hashes](../worktrees/clean-gast-dual15/experiments/gast_dual15/split_sha256.json) · [Participant counts](../worktrees/clean-gast-dual15/experiments/gast_dual15/cohort_sha256.json) · [Class order and prompts](../worktrees/clean-gast-dual15/configs/tasks.yaml)

## 2. Training and evaluation

Each seed trains a five-task source from the pretrained backbone. Each new specialist starts independently from the folded source, with fresh adapters. Only the specialist's task supplies its EEG training data. Joint10 starts from pretraining and uses all ten training sets together. All mergers within a backbone and seed receive the same specialist snapshots.

| Backbone | Frozen transformer blocks | Adapted blocks | EEG head |
|---|---|---|---|
| LEAF | 0–9 | 10–11 | Self-supervised Tower plus six-band log power and channel correlations |
| CBraMod | 0–9 | 10–11 | Native 200-sample patches, temporal moments and electrode attention |
| REVE-base | 0–19 | 20–21 | 200-sample patches with 20-sample overlap, electrode coordinates and the same electrode head design |

The trainable head accompanies LoRA on attention projections and both feed-forward matrices. Rank and scaling parameter are 16 for the source and specialists, 32 for Joint10. Each of 384 AdamW steps uses 48 class-balanced samples per task with replacement, averaging one-hot binary cross-entropy losses equally across tasks. Weight decay is 0.01. The head, source adapters and joint adapters use a learning rate of 0.0005. Specialist adapters use 0.0003. Among snapshots at steps 96, 192 and 384, each training run retained the one with the highest mean validation balanced accuracy on its own tasks, breaking ties in favor of the earliest snapshot.

**Metric.** Within each dataset and seed, pool the final confusion counts, compute recall for every class and average those recalls. Average the resulting balanced accuracies (BAcc) equally over datasets, regardless of trial counts. At stage five the ten-task score equals half the sum of the five-source and five-arrival means. Tables report percentages. Differences use percentage points (pp) calculated before rounding. Seeds 0, 1 and 2 share partitions. The ± values in Table 1 are sample standard deviations across training seeds.

## 3. Table 1 — Fixed-size comparisons

Task Arithmetic, TIES, DARE-TIES and TSV-Global test whether direct parameter updates suffice. WUDI and JNSP add two checkpoint-based approaches to interference between specialist updates. Both use the shared EEG classifier adaptation below. No external method receives GAST's semantic regression. The uniform mean and semantic KRR controls appear in [Table 2](GAST_Factorial.md).

| Method | LEAF | CBraMod | REVE-base |
|---|---:|---:|---:|
| Unmerged source | 47.15 ± 1.35 | 39.34 ± 0.52 | 50.49 ± 0.23 |
| Task Arithmetic | 48.55 ± 2.18 | 40.84 ± 2.09 | 56.06 ± 0.40 |
| TIES | 47.89 ± 1.83 | 40.95 ± 2.01 | 56.48 ± 0.81 |
| DARE-TIES | 47.68 ± 0.97 | 41.37 ± 1.71 | 55.33 ± 1.21 |
| TSV-Global | 46.39 ± 2.55 | 42.61 ± 0.35 | 55.29 ± 0.76 |
| WUDI (EEG adaptation) | 44.14 ± 1.67 | 40.99 ± 0.66 | 49.34 ± 1.51 |
| JNSP (EEG adaptation) | 48.28 ± 3.05 | 39.51 ± 0.51 | 53.31 ± 0.98 |
| **GAST-Mean** | 54.77 ± 0.40 | 45.09 ± 0.63 | 59.05 ± 0.92 |

**Implementation scope.** The [original protocol](../worktrees/clean-gast-dual15/experiments/gast_dual15/PROTOCOL.md) and its extension fix Task Arithmetic gains of 0.35 on LEAF and 0.30 on CBraMod and REVE-base. TIES retains the largest 50% by magnitude per tensor, resolves signs and uses gain 0.7. DARE-TIES first drops half the entries and doubles retained values. TSV-Global uses a per-expert rank budget and gain 1. These are the recorded benchmark settings. Their status as universal paper defaults has not been established.

The [additional final protocol](../worktrees/clean-gast-dual15/experiments/baselines15/FINAL.md) fixes unit gain for both added methods. WUDI starts at the summed update and runs 300 Adam steps at 0.00001 using an analytic gradient on top projections and linear head weights. JNSP uses rank 16, a minimum matrix dimension of 64 and an SVD basis for the peer union. Both apply their operators to eligible shared classifier matrices because separate task-specific heads are unavailable. Other weights remain at source. Report these as EEG adaptations. Earlier development searches are excluded.

[Original endpoint scores](data/locked-all-methods.csv) · [Additional endpoint scores](data/wudi-jnsp-final.csv) · [Per-task results](data/wudi-jnsp-per-task.csv)

## 4. Where does the endpoint gain come from?

| Backbone | GAST sources (%) | GAST arrivals (%) | Sources vs source (pp) | Arrivals vs source (pp) | Sources vs semantic KRR (pp) | Arrivals vs semantic KRR (pp) |
|---|---:|---:|---:|---:|---:|---:|
| LEAF | 51.40 | 58.14 | -1.72 | +16.95 | +0.54 | +2.46 |
| CBraMod | 39.32 | 50.85 | -1.12 | +12.62 | +0.35 | +2.14 |
| REVE-base | 60.95 | 57.15 | -0.30 | +17.43 | -0.73 | +2.88 |

Relative to the unmerged source, the three-seed mean increases on every arrival for every backbone. The smallest gain is +1.41 pp on CBraMod for SEED-3. Source-task losses are visible even when average retention looks strong. For example, REVE-base loses 2.55 pp on OpenBMI SSVEP despite a 0.30 pp mean loss across source tasks.

The [per-task comparison](data/wudi-jnsp-per-task.csv) also distinguishes overall performance from performance on individual datasets. GAST-Mean exceeds JNSP on 30 of 30 integrated task–backbone pairs and WUDI on 26 of 30. WUDI leads on CBraMod IV-2a and SEED-3, and on REVE-base Upperlimb and ADHD. These counts describe correlated comparisons across fixed tasks.

[Table 2](GAST_Factorial.md) isolates semantic regression, subspace protection and transport. Relative to semantic regression alone, the full model improves arrival BAcc on every backbone. Its source-task difference is negative on REVE-base. The [design discussion](GAST_Design_Discussion.md) explains the module contrasts.

### Semantic responses under alternate instructions

![Class-specific distances to specialist targets on all five arrivals](figures/results/semantic-class-errors.png)

**Semantic regression brings the merged head closer to the specialist for all 14 arrival classes.** Each line represents one class. The center is the unchanged source response. The star marks an exact match to the specialist. Each arrow connects the ablation without semantic fitting (gray, cell 011) to GAST-Mean (teal, cell 111). Both retain protection and transport. The remaining gap to the star is the mean relative response error on the same scale for every class. Angles only separate labels.

For example, follow the Foot line in BCIC IV-2a. Its relative error falls from 0.832 to 0.109. The Left class improves more modestly, from 0.833 to 0.625. The quotes show one example per task. Each point averages all alternate instructions for that task across three backbones and seeds 0–2. IV-2a, Upper Limb and SEED-III each have nine alternate instructions, Workload has one and ADHD has two. The figure measures the response of the language-conditioned head before EEG scoring.

[All-class PDF](figures/results/semantic-class-errors.pdf) · [Class means and paired counts](data/semantic-class-errors.csv)

**Full-dimensional check.** Across all five arrivals the text bank provides 30 additional task–instruction pairs. We keep the class names and order fixed. For each alternate anchor we measure the Euclidean discrepancy between the merged response change and the corresponding specialist target, divided by the target norm. The error falls in all 864 matched class–instruction–backbone–seed comparisons. Averaging classes and wordings within task, then equally weighting tasks, backbones and seeds, reduces mean relative error from 0.836 to 0.169. These comparisons share checkpoints and prompts.

**Final EEG check.** On the same five arrival test sets we average balanced accuracy over alternate wordings within task, then over tasks, seeds and backbones. GAST-Mean reaches 55.33% with alternate instructions and 55.38% with the originals. Under the alternate instructions, the matched ablation scores 47.14% and the existing shuffled-correspondence control scores 51.44%. Both controls also change little with rewording. This post hoc test shows that the advantage of the semantic fit persists under the archived phrasings. The test uses known class names and the original EEG cohorts.

[Responses and EEG scores](data/semantic-alignment.csv) · [Reproduction](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/README.md#language-alignment-under-alternate-instructions)

### Supplement — What do the three-class responses look like?

![Upper Limb and SEED-III responses without semantic fitting, with GAST and under exact specialist matching](figures/results/semantic-alignment.png)

**Semantic regression recovers class-specific responses when instructions are reworded.** The two rows show the three-class arrivals. Stars mark the mean specialist targets for the original instruction. Each color denotes a candidate. Dots show the change in the language-conditioned head response relative to the source under nine alternate wordings, three backbones and three seeds. Solid triangles join the three class means. Left and middle use Table 2 cells 011 and 111, which share the protected projections and transport. The right column shows the exact target from the corresponding specialist for each alternate instruction. It is a reference for the fit. Each header gives one example of the nine wording changes.

**Geometry.** For each task, backbone and seed, the three original targets define a plane. Center them at their centroid, divide by their root mean square radius, and apply the same orthogonal projection and scale to all three columns. The vectors concatenate the query and readout changes induced by each class anchor. Specialist direct readouts use the transport from Section 3. Each point represents a text-conditioned weight response before EEG scoring.

[PDF](figures/results/semantic-alignment.pdf)

## 5. Figure 3 — Acquisition through the sequence

Stage zero is the source. Stages 1–5 follow the arrival order in Section 1. At each stage, evaluate all ten tasks, the five source tasks and the arrivals incorporated so far. The first curve includes future tasks, while the third grows its evaluation set. For WUDI and JNSP, [stages 1–4](../worktrees/clean-gast-dual15/experiments/baselines15/STAGES.md) were directly evaluated. The endpoints reuse the final results.

| Ten-task normalized area under the curve (%) | LEAF | CBraMod | REVE-base |
|---|---:|---:|---:|
| Task Arithmetic | 47.38 | 39.86 | 53.29 |
| TIES | 46.04 | 39.62 | 53.09 |
| DARE-TIES | 45.86 | 39.90 | 52.46 |
| TSV-Global | 43.90 | 40.39 | 50.70 |
| WUDI (EEG adaptation) | 43.03 | 38.95 | 48.20 |
| JNSP (EEG adaptation) | 44.12 | 38.84 | 49.43 |
| **GAST-Mean** | 49.96 | 41.11 | 54.30 |
| Joint10 | 56.26 | 50.51 | 61.01 |

Average the five unit-width trapezoids within each seed. Joint10 is a constant reference trained with all ten tasks. GAST-Mean has the largest area among the direct mergers in the figure. Its CBraMod score falls from 40.92% at stage 2 to 40.30% at stage 3. A stronger endpoint does not imply monotonic improvement.

**Transfer.** At each stage, plasticity measures the newest task alone. Backward transfer compares earlier arrivals to their own first incorporated scores. Forward transfer compares still-unseen arrivals to the same-seed source. Averaging forward transfer over stages 1–4 gives −1.82, +0.08 and +0.21 pp in backbone order. All three paired intervals include zero. This sequence supports acquisition after incorporation. Evidence for improved performance before arrival is inconclusive.

[Figure 3](figures/results/fig3-continual-merging.pdf) · [Transfer panels](figures/results/fig3-transfer.pdf) · [Stage scores and AUC](data/fig3-ten.csv) · [Trajectory metrics](data/fig3-trajectories.csv) · [Per-task curves](data/fig3-per-task.csv)

## 6. Figure 4 — Which expert corrections survive consolidation?

![Cross-task class similarity, recovery of expert corrections and closure of the balanced accuracy gap](figures/results/fig4-expert-recovery.png)

**Figure 4. Semantic regression helps the merged model reproduce specialist corrections.** (a) Cosine similarities between the 14 arrival anchors (rows) and 17 source anchors (columns) form the cross-task block of the semantic kernel. BMI denotes OpenBMI motor imagery and WL denotes Workload. (b) Among trials the source misclassified and the specialist classified correctly, markers show the percentage the merged model also classified correctly. (c) Using all arrival trials, bars show how much of the balanced accuracy gap between source and specialists each merger closes. The three conditions share the same encoder merge and correspond to Table 2 cells 000, 100 and 111.

The Left and Right anchors align across motor imagery datasets despite changes in candidate order and vocabulary. The Neutral anchor in SEED-III also aligns with Neutral in SEED-IV and SEED-V. These similarities enter the ridge solve through the kernel. To test whether fitting semantic responses helps preserve decisions, we compare uniform averaging with semantic regression alone on identical EEG trials.

Semantic regression increases the fraction of specialist corrections retained in all 15 task–backbone pairs after averaging seeds. On LEAF, CBraMod and REVE-base, respectively, the five-task averages rise from 33.4%, 23.1% and 26.0% to 69.8%, 60.4% and 60.8%. Full GAST-Mean reaches 76.1%, 64.1% and 67.0%. Across all arrival trials, GAST-Mean closes 83.6%, 58.8% and 77.7% of the gap from source to specialists.

**Measurement.** This post hoc analysis pairs native predictions on the five final arrival datasets at stage 5. For each task and seed, panel (b) uses the same eligible trials for all three mergers. We average these conditional percentages over seeds 0–2 and give tasks equal weight in the summary. Panel (c) computes $100(B_m-B_0)/(B_e-B_0)$ after averaging native balanced accuracy over the same five tasks and three seeds for each model. Here $B_m$ is merged accuracy, $B_0$ is source accuracy and $B_e$ averages each specialist on its own task. Panel (b) measures conditional success on corrected trials. Panel (c) includes both gains and losses across all trials.

[Vector PDF](figures/results/fig4-expert-recovery.pdf) · [Paired counts and balanced accuracies](data/fig4-expert-recovery.csv) · [Anchor similarities](data/fig4-anchor-similarity.csv) · [Reproduction](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/README.md#figure-4)

### Figure 5 — Does the merger follow the specialist on the same EEG trials?

![Paired specialist and merged decision margins on five arrival tasks](figures/results/fig5-response-geometry.png)

**Figure 5. GAST more closely reproduces specialist decision margins across five arrival tasks.** Each panel pairs the specialist (horizontal axis) with a merged model (vertical axis) on the same final EEG trials. The margin is the logit of the recorded class minus the largest competing logit. Positive values indicate correct predictions. The orange diagonal marks equal margins. Gray lines mark zero. Darker blue indicates higher density relative to the panel peak. Rows correspond to Table 2 cells 000, 100 and 111. Each column includes all final trials for that task across three backbones and seeds 0–2.

**Reading the figure.** On Upper Limb and Workload, uniform averaging compresses many responses near the horizontal decision boundary even when the specialist has a large margin. Semantic regression restores much of the diagonal pattern. On SEED-III, the density concentrates further around the diagonal with the full model. In the upper right, both models are correct. In the lower left, both make an error, potentially on different classes.

**Check in the original predictions.** Across the 15 task–backbone pairs, mean top-class agreement with the specialist is 51.3% for uniform averaging, 68.5% for semantic regression and 72.6% for GAST-Mean. Relative to uniform averaging, GAST-Mean improves agreement in all 15 pairs after averaging over seeds. Relative to semantic regression, it improves agreement in 13 of 15. These are descriptive comparisons on the same final split. Figure 4 measures the subset of correct specialist decisions that fix source errors.

**Construction.** Each seed and backbone evaluates the same 10,811 final trials across the five arrivals. Within each task, backbone and seed we divide both margins by the root mean square of that specialist's margins. The same scale applies to every row. The mean absolute difference of the normalized margins falls from 0.775 to 0.633 to 0.571, giving each task and backbone equal weight. The relative reduction from uniform averaging to GAST-Mean is 26.3%. The largest task-level reductions are on Workload (34.3%) and ADHD (32.8%). For display only, both axes use the same inverse hyperbolic sine transformation. Tick labels show normalized margins. Repeated evaluations of a trial remain paired and do not add independent participants.

[Figure 5 PDF](figures/results/fig5-response-geometry.pdf) · [Per-seed checks](data/fig5-response-checks.csv) · [Reproduction](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/README.md#trial-maps)

### Supplement — How do the class responses change on each backbone?

**Response distributions for all five arrivals.** The [three-page supplement](figures/results/arrival-response-maps.pdf) gives one page each to LEAF, CBraMod and REVE-base. Each row fits a single UMAP to four sets of matched responses from one task. Stars locate the specialist's mean projected response for each true class. Blue shading shows the Gaussian kernel density relative to each panel's peak. Compare the four columns within a row. Each row has independent axes and orientation.

In the [CBraMod example](figures/results/arrival-response-maps-cbramod.png), the response distribution under uniform averaging sits apart from the specialist on both motor tasks. Semantic regression moves the bulk of the distribution toward the specialist on these tasks and on SEED-III. The paired analysis in Figure 5 checks whether the same trials also have similar margins.

We use all final trials for IV-2a, Upper Limb, Workload and ADHD. SEED-III uses a uniform sample of 1,800 trials without replacement. Each trial contributes a vector of all centered class logits concatenated across three seeds. Ground-truth labels enter only when placing the stars after projection. The stars are empirical centers, which can lie between modes. Shared density regions alone do not establish trial-level agreement.

### Supplement — Where do the ten tasks overlap?

![Trial features from ten integrated tasks for each GAST-Mean backbone](figures/results/umap-tasks.png)

**UMAP of GAST-Mean features before class scoring.** Each point represents one final EEG trial. We sample 240 trials per task across five source and five arrival datasets. The same trials appear in all three panels. The three SEED datasets overlap in each map. The two OpenBMI tasks largely coincide on LEAF and occupy separate regions on REVE-base.

For each trial we average the attention features over all candidate queries, retain the direct spectral or spatial features, and normalize each feature path to unit length. We concatenate and normalize the paths within each seed, then concatenate the three seed vectors. We fit a separate cosine-distance UMAP per backbone and color points by dataset after projection. The maps include prompt-conditioned features, so both task descriptions and recording characteristics can contribute to the layout.

[PDF](figures/results/umap-tasks.pdf) · [Reproduction](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/README.md#trial-maps)

## 7. Table 3 — Deployment trade-offs

| Backbone | GAST (%) | Prompt router (%) | Six-model ensemble (%) | Joint10 (%) | Single / folded bank / estimated compact bank (MB) |
|---|---:|---:|---:|---:|---:|
| LEAF | 54.77 | 57.29 | 51.74 | 56.26 | 83.23 / 170.70 / 113.03 |
| CBraMod | 45.09 | 50.08 | 41.93 | 50.51 | 27.75 / 84.42 / 70.47 |
| REVE-base | 59.05 | 61.70 | 57.05 | 61.01 | 285.37 / 453.60 / 333.27 |

For each candidate anchor, the prompt router finds its highest cosine similarity to each checkpoint’s training anchors. It chooses the checkpoint with the highest average across candidates. It matches the dataset-ID oracle on the native ten-task endpoint and outperforms GAST on every backbone. Both GAST and the prompt router require one EEG forward pass at deployment. The offline evaluation scored all bank members to compare routing rules. The ensemble averages six sets of logits. Joint10 uses one pass and has access to pooled training EEG.

Decimal MB count deployed tensors, including the frozen prefix once. The folded bank retains six model variants. The compact estimate stores the source plus five heads and five rank-16 adapter sets. Its estimated savings from switching to GAST are 26.37%, 60.62% and 14.37%. Neither inference latency nor peak memory follows from this calculation. The merger still needs the arrived checkpoints.

[Tensor counts](data/storage.csv) · [Routing implementation](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/routers.py) · [Accuracy and seed variation](data/locked-all-methods.csv)

## 8. Robustness and statistical scope

| GAST minus semantic KRR | Ten-task gain (pp) and 95% interval | Holm p across three backbones | Holm p in broader exploratory family |
|---|---:|---:|---:|
| LEAF | +1.50 [+0.56, +2.52] | 0.0270 | 0.2433 |
| CBraMod | +1.24 [+0.68, +1.76] | 0.0054 | 0.0290 |
| REVE-base | +1.07 [+0.69, +1.46] | 0.0161 | 0.1044 |

The [post hoc participant study](../worktrees/clean-gast-dual15/experiments/subject_stats15/PROTOCOL.md) averaged paired counts over seeds within participant before recomputing pooled BAcc. Its 130 participant–task records form 118 known clusters. It used 10,000 paired bootstrap draws and 100,000 two-sided sign flips, sharing draws across OpenBMI tasks and stratifying ADHD bootstrap samples by diagnosis. The narrower family was specified for this supplement. These tests address the internal semantic KRR contrast only. No corresponding participant-level significance claim follows for WUDI or JNSP.

Excluding SEED tasks gives gains of +0.99, +1.52 and +1.39 pp. Excluding tasks with fewer than five final participants gives +1.01, +0.35 and +0.43 pp. Under the latter restriction the LEAF and REVE-base intervals include zero. The remaining task mix matters.

| Backbone | Five OOD datasets, source → GAST (%) | Eight blind Left/Right datasets, source → GAST (%) |
|---|---:|---:|
| LEAF | 53.54 → 52.91 | 58.68 → 58.47 |
| CBraMod | 50.09 → 51.09 | 52.49 → 54.57 |
| REVE-base | 56.56 → 56.93 | 61.29 → 63.02 |

The LEAF decreases and the overlap between the two evaluations limit claims about transfer. In a separate [LEAF protocol conflict study](../worktrees/clean-gast-dual15/experiments/gast_dual15/README.md), the label Foot referred to motor imagery in IV-2a and execution in HighGamma3. Changing the relation descriptors in semantic KRR shifted the two-task mean from 43.64% to 42.34%. This diagnostic used a separate HighGamma3 specialist and a different task set. It cannot establish that renaming a class resolves protocol conflict.

[Paired contrasts](data/macro_contrasts.csv) · [Sensitivity](data/sensitivity.csv) · [Within-task contrasts](data/subject_task_contrasts.csv) · [Participant report](../worktrees/clean-gast-dual15/experiments/subject_stats15/README.md)
