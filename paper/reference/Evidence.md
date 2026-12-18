# Evidence guide and provenance

[Writing index](../README.md) · [Results workbook](../data/SEAM_results.xlsx) · [Aggregate scores](../data/details/aggregate-records.zip) · [Source excerpts and protocols](study-sources.zip)

## What the package covers

The scope is the **three-backbone SEAM study** and its associated supplementary experiments. SEAM is the primary mean-top configuration. The archived names `gast_mean`, `GAST-Mean` and factorial `111` identify it. Keep those names in raw tables and use SEAM in prose. Backbones `leaf`, `cb` and `reve` are LEAF, CBraMod and REVE-base. A numeric suffix such as `/3` is the number of incorporated specialists. The source at stage zero is shared.

The original three-backbone lock is `gast/locked-3backbone` at `9ce5278c77a27d5e3e44847e79d412c1a9838eb7`. WUDI, JNSP, statistical tests, factorial cells and visual diagnostics were evaluated subsequently. The package was assembled on `paper/gast-icml` from checkout base `1eba3ef9bf29f2179dca72001468ec16b053a9b3` plus local figure and documentation changes. The trial cohorts overlap prior experiments. Auxiliary readouts selected using test outcomes and unrelated research branches are outside the paper comparisons.

### Numerical evidence

The workbook has a linked index and one sheet per CSV. Use filters on `split`, `backbone`, `method`, `view`, `metric` and `k` as applicable. Original and derived exports overlap. **Do not concatenate them as independent observations.** The workbook preserves the numeric input values with rounding for display.

| Need | Where to look | Coverage |
|---|---|---|
| One row per method | [Wide endpoints](../data/details/results-wide.csv) | 21 development and 23 final entries per backbone, including controls and references |
| Per-seed values | [Endpoints](../data/details/endpoints.csv) and [by task](../data/details/endpoints-by-task.csv) | Five metrics and 15 native plus eight overlapping blind views |
| Merge progress | [Definitions and headline values](../data/trajectory-notes.md), [six stages](../data/details/progress-ten.csv), [all metrics](../data/details/progress.csv), [by task](../data/details/progress-by-task.csv) | 84 method–backbone–split curves, 4,572 metric rows, 11,280 task rows |
| Optimizer progress | [Selection](../data/details/training-progress.csv) and [task histories](../data/details/training-tasks.csv) | 144 fits × 3 checks, 939 task-level scores. 63 main fits, 3 HighGamma3, 54 depth, 18 enhanced and 6 original timing reruns |
| Modules | [Cells](../data/factorial-cells.csv), [effects](../data/factorial-effects.csv), [tasks](../data/factorial-tasks.csv), [internal contrasts](../data/details/contrasts.csv) | S/P/T combinations, interactions, conditional effects. Internal contrasts retain archived names and rounded pp values. |
| Uncertainty | [Paired contrasts](../data/macro_contrasts.csv), [within-task](../data/subject_task_contrasts.csv), [sensitivity](../data/sensitivity.csv) | Participant-cluster inference and sensitivity, distinct from SD across training seeds |
| Supplementary runs | [Depth](../data/details/depth.csv), [Foot case](../data/details/foot.csv), [encoder](../data/details/enhanced.csv), [training time](../data/details/training-time.csv), [inference time](../data/details/inference-time.csv) | Separate designs and measurement units |
| Historical selection | [Pilot](../data/details/pilot.csv) and [development experiments](../data/development-baselines.csv) | Development only. Historical hybrid and gain probes have no role in the six-method table. |

For source-of-record comparisons, [the locked endpoints](../data/locked-all-methods.csv) and [WUDI/JNSP export](../data/wudi-jnsp-final.csv) remain available. The new tables recompute balanced accuracy from aggregate confusion counts in double precision. Small rounding differences from stored float32 and two-decimal summaries are expected. Form changes before rounding. Percentages such as 54.77 are already on a 0–100 scale.

### Original records

The [compressed results](../data/details/aggregate-records.zip) contain `scores-and-confusions.csv`, with 38,136 aggregate observations, the original summary JSON files, alternate-wording summaries and LEAF Enhanced results. Rows are identified by study, split, backbone, dataset, seed, variant and view. The confusion field is a JSON matrix. Rows are true labels and columns are predictions in the [candidate order](../data/details/datasets.csv). Blind matrices always use Left, Right. Trial counts recur across methods. A row is a model evaluation, never a new participant.

| Study key | Rows | Meaning |
|---|---:|---|
| `locked` | 29,916 | Original and extended three-backbone records |
| `direct` | 1,134 | WUDI and JNSP supplemental runs, including prefix stages |
| `factorial` | 1,656 | Eight cells and all native and blind views |
| `development` / `earlier_dev` | 2,790 / 1,860 | Archived exploratory runs only |
| `enhanced` | 432 | LEAF single-tower evaluation |
| `depth` | 216 | Adaptation depth diagnostics |
| `foot` | 132 | Separate protocol-conflict cases |

## Study protocols

The [source archive](study-sources.zip) is a reading copy. It preserves historical identifiers and selected implementation files, protocols and figure scripts under their project paths. Its `SHA256SUMS` identifies the snapshot. Experimental code and original results remain in the parent checkout. Re-execution requires the corresponding data, weights and local Python environment. No participant mappings, recordings, activation caches or checkpoints are included.

| Study | Path inside archive | What it establishes |
|---|---|---|
| Source and independent experts | `experiments/gast_dual15/PROTOCOL.md` and `engine.py` | Population, checkpoint selection, frozen initialization and settings |
| Model and classifier | `experiments/gast_dual15/{data,head,features,spectrum,leaf_top,cb_top}.py` | Input order, text bank, LoRA, forward passes and losses |
| Consolidation | `experiments/gast_dual15/{integration,relations}.py` | Averaging, S/P/T operators, alternative kernels and direct methods |
| REVE, routers and covariance | `experiments/icml_strengthen15/{PROTOCOL.md,pipeline.py,reve_top.py,routers.py,cov_gast.py}` | Third backbone and alternative information budgets |
| Direct comparisons | `experiments/baselines15/{FINAL.md,STAGES.md,operators.py,stages.py}` | Unit-gain WUDI and JNSP, eligibility rules, additional stages |
| Ablation and figures | `experiments/baselines15/factorial/` | Eight cells, post hoc response probes, class errors and projection choices |
| Statistics | `experiments/subject_stats15/{PROTOCOL.md,analyze.py}` | Paired inference and multiple comparisons |
| LEAF variant | `experiments/leaf_enhanced15/` | Training, comparison and timing conditions |

The [architecture reference](Architecture.md) and [training specification](Training.md) describe the implementation without requiring the source archive. For regeneration, run the included `writing_tools/evidence.py` from the full study checkout with the original local data and artifacts. The script verifies the selected checkpoint hashes, row splits, matrix shapes, confusion-derived scores and overlapping tables. The workbook and slides can then be rebuilt with `writing_tools/book.py` and `writing_tools/deck.py`. The latter use XlsxWriter, lxml, python-pptx, Matplotlib, Pillow and Liberation Sans. The plotting code in the archived participant study is hash-locked. Its display-only naming change is supplied separately as `writing_tools/report.patch`.

### Initialization fingerprints

| Asset | SHA-256 |
|---|---|
| LEAF self-supervised Tower | `bd5c29ddc047d0765fe72cbd4ee5e95b2bba37dd8632c2bfd31185fc010163ee` |
| CBraMod | `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` |
| REVE-base | `8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe` |
| REVE position bank | `4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13` |
| `mpnet-base.npy` | `b17a065c4ddfa371ac977a7256a64f5fb27f17c9aad1faf4ea905ce3c64a798b` |
| `mpnet-base.txt` | `352db4084ee0beab309c515d5d39c5fdf9dec4dc49be02336ce07dda6bbc4f2c` |

## Participant inference

The primary ten-task contrast pairs SEAM with semantic KRR. Average the three seed contributions within participant. Preserve the same participant across both OpenBMI datasets. The ten datasets provide 130 dataset–participant records and 118 clusters. Bootstrap entire participants within cohorts and rebuild task-level class totals. Use 10,000 resamples for percentile intervals and 100,000 paired sign flips for the two-sided macro test, with a plus-one Monte Carlo correction. The primary family uses Holm adjustment across three backbones. The macro generator seed is 20261201 plus the sensitivity flag. Within-task tests use seed 24680 plus task index and enumerate all signs up to 16 participants. The [statistical discussion](../SEAM_Experiments.md#8-robustness-and-statistical-scope) explains the alternative clustering and task restrictions. Factorial intervals are exploratory.

## Reading the visual evidence

- The [three-session plot](../figures/results/semantic-clusters.pdf) shows 1,384 trials from three selected REVE-base sessions. In each row, average logits over seeds 0–2, project every model onto the same first two principal axes of the specialist class means, and keep a common scale across columns. Stars are those specialist means. Gaussian KDE uses bandwidth factor 0.42. Normalize each class density to its own peak and blend independently of draw order. Color intensity cannot estimate class frequency. The matched control uses P and T and omits semantic fitting. Session examples illustrate the mechanism. Quote the [full ablation](../SEAM_Factorial.md) for aggregate effects.
- The [14-class comparison](../figures/results/semantic-class-errors.pdf) probes weight responses to alternate instructions before EEG scoring. Its stars mark exact target agreement. The [alternate-wording plane](../figures/results/semantic-alignment.pdf) shows responses for the two three-class tasks. The corresponding specialist targets are an ideal reference for the regression objective.
- The [recovery](../figures/results/fig4-expert-recovery.pdf) and [paired margin](../figures/results/fig5-response-geometry.pdf) plots measure EEG predictions. The [feature projection](../figures/results/umap-tasks.pdf) concerns task overlap. Use the [experiment notes](../SEAM_Experiments.md) for denominators and captions. The additional density and session plots are exploratory, including a subset selected on separation. Keep the full cohort results as the quantitative evidence.

## Development history

The early LEAF seed-0 pilot compared ten optimizer updates per round with a single mean-gradient update on development data. The ten-task mean moved from 53.23% to 61.04%. The number of optimizer updates changed, so the observation motivated a fixed training convention. The multi-seed Joint10 comparison is reported separately. The [two pilot rows](../data/details/pilot.csv) are transcribed from section 4.1 of `research-notes/EEG_Continual_Consolidation_GAST_Design_and_Seed0_Dossier_1127.md`. The depth study then varied adaptation scope under a common neural head. Use [design discussion](../SEAM_Design_Discussion.md) for the rationale and trade-offs.
