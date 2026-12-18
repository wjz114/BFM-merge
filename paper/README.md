# SEAM · Paper and presentation materials

[English outline](SEAM_ICML_Outline.md) · [PowerPoint](presentation/SEAM.pptx) · [Slide PDF](presentation/SEAM.pdf) · [Results workbook](data/SEAM_results.xlsx) · [LaTeX tables](reference/Tables.tex)

**Can one EEG model acquire five independently trained specialists using their checkpoints and task descriptions?** On three backbones, SEAM improves mean balanced accuracy on the five arrivals by 12.62–17.43 percentage points relative to the unmerged source. The mean on the original tasks falls by 0.30–1.72 points. SEAM leads the six selected direct mergers on the ten-task endpoint under the evaluated settings. A prompt-routed bank remains more accurate and stores more weights.

Use **SEAM** in manuscript text, slides and figures. The original result keys are `gast_mean`, `GAST-Mean` and factorial cell `111`. Each backbone uses its own compatible experts and shared head. The consolidation rule is common across backbones.

## Write the paper

| Start with | What it provides |
|---|---|
| [Motivation and contributions](SEAM_Motivation.md) | Opening example, technical problem, main claims, evidence and questions to anticipate |
| [ICML outline](SEAM_ICML_Outline.md) | Section order, argument, proposed figures and appendix scope |
| [Methodology](SEAM_Methodology.md) | Anchor construction, protected updates, transport, ridge regression and stage algorithm |
| [Architecture](reference/Architecture.md) | Module inputs and outputs, tensor dimensions, encoder and readout equations, LoRA placements and counts |
| [Training specification](reference/Training.md) | Splits, loss, sampling, precision, optimization, checkpoint selection, controls and baseline settings |
| [Design discussion](SEAM_Design_Discussion.md) | Why these components, alternatives, trade-offs and evidence limits |
| [Experiments and results](SEAM_Experiments.md) | Cohorts, primary and supplementary results, interpretation, captions, storage and uncertainty |
| [Factorial ablation](SEAM_Factorial.md) | All eight S/P/T configurations and paired effects with intervals |
| [Evidence guide](reference/Evidence.md) | Data dictionary, original run identifiers, selected source files, protocols and numerical checks |

## Prepare a talk

Use the [13-slide deck](presentation/SEAM.pptx) with editable text and numbers, or the [PDF handout](presentation/SEAM.pdf). [Speaker notes](presentation/Speaker_notes.md) give a short and full route, talking points and source links. For a technical audience, add the [training diagram](figures/methods/training.pdf) and [tensor inventory](data/details/tensor-inventory.csv). For a results talk, pair the [14-class response comparison](figures/results/semantic-class-errors.pdf) with [three EEG sessions](figures/results/semantic-clusters.pdf). The former measures generated weights and the latter shows EEG trial responses.

## Use the numbers

Final equal-task balanced accuracy in percent, mean ± sample SD over training seeds 0, 1 and 2. Changes are in percentage points versus the matching unmerged source. [Per-seed source data](data/details/endpoints.csv)

| Backbone | Ten tasks | Original five | New five | Change on original | Change on new |
|---|---:|---:|---:|---:|---:|
| LEAF | 54.77 ± 0.40 | 51.40 | 58.14 | −1.72 | +16.95 |
| CBraMod | 45.09 ± 0.63 | 39.32 | 50.85 | −1.12 | +12.62 |
| REVE-base | 59.05 ± 0.92 | 60.95 | 57.15 | −0.30 | +17.43 |

- Use the [workbook](data/SEAM_results.xlsx) to filter the 45 CSV tables. [Tables.tex](reference/Tables.tex) supplies the main comparison, ablation, deployment and six-stage tables. Load `booktabs` in the manuscript.
- For **merge progress**, use [stages 0–5 and AUC](data/details/progress-ten.csv), [all stage metrics](data/details/progress.csv), [task-level scores](data/details/progress-by-task.csv) and [metric definitions](data/trajectory-notes.md). WUDI and JNSP include measured intermediate points for all ten integrated tasks.
- For **training progress**, use [validation and checkpoint selection](data/details/training-progress.csv) and [per-task validation](data/details/training-tasks.csv). The recorded checkpoints are steps 96, 192 and 384.
- For **configuration**, use [datasets and class order](data/details/datasets.csv), [prompts](data/details/prompts.csv), [channel order](data/details/montage.csv), [hyperparameters](data/details/hyperparameters.csv) and [parameter counts](data/details/parameters.csv).
- For **auditing**, use [aggregate scores and confusion counts](data/details/aggregate-records.zip) and [study sources](reference/study-sources.zip). The original study lock is `9ce5278`. Later evaluations reuse the final cohorts. The package excludes raw EEG, checkpoints and participant-level records.

## Figure index

PDF is the publication format. Matching PNG files are available for slides, and selected diagrams also include SVG sources.

| Role | Artwork | Supporting evidence |
|---|---|---|
| Setting and architecture | [Independent training](figures/methods/training.pdf) · [Arrival order](figures/methods/sequential-arrivals.pdf) | [Splits](data/details/splits.csv) |
| Method | [Language alignment](figures/methods/language-alignment.pdf) · [Merge step](figures/methods/merge-step.pdf) | [Anchor sizes](data/details/anchor-steps.csv) |
| Figure 3 | [Continual merging](figures/results/fig3-continual-merging.pdf) · [Transfer](figures/results/fig3-transfer.pdf) | [Curves](data/fig3-trajectories.csv) · [Per-task points](data/fig3-per-task.csv) |
| Semantic fit | [All 14 classes](figures/results/semantic-class-errors.pdf) · [Alternate instructions](figures/results/semantic-alignment.pdf) | [Class errors](data/semantic-class-errors.csv) · [EEG scores](data/semantic-alignment.csv) |
| Figure 4 | [Expert corrections](figures/results/fig4-expert-recovery.pdf) | [Paired counts](data/fig4-expert-recovery.csv) · [Anchor similarity](data/fig4-anchor-similarity.csv) |
| Figure 5 | [Paired trial responses](figures/results/fig5-response-geometry.pdf) | [Response checks](data/fig5-response-checks.csv) |
| Trial illustrations | [REVE-base clusters](figures/results/semantic-clusters.pdf) · [Arrival maps](figures/results/arrival-response-maps.pdf) · [UMAP](figures/results/umap-tasks.pdf) | [How to read the plots](reference/Evidence.md#reading-the-visual-evidence) |
| Uncertainty | [By backbone](figures/statistics/primary_forest.svg) · [By dataset](figures/statistics/dataset_forest.svg) | [Paired tests](data/macro_contrasts.csv) · [Sensitivity](data/sensitivity.csv) |

Keep the six direct comparison methods separate from internal KRR controls and earlier development sweeps. WUDI and JNSP use the shared EEG classifier adaptations documented in the [comparison settings](reference/Training.md#4-comparison-settings). The LEAF Enhanced run has a separate expert set and belongs in the [encoder discussion](SEAM_Design_Discussion.md#8-why-keep-the-original-leaf-encoder).
