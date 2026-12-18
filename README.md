# BFM-merge · SEAM

SEAM consolidates independently trained EEG specialists into one language-conditioned model.
**Merging requires no replay of old or new EEG trials.** At each arrival, SEAM uses
the original source checkpoint, the specialist checkpoints received so far, and
the task instructions and candidate class names. Each specialist trains on its
own task. Evaluation uses held-out EEG to measure acquisition and retention.

[Paper and figures](paper/README.md) · [Method](paper/SEAM_Methodology.md) · [Architecture](paper/reference/Architecture.md) · [Results workbook](paper/data/SEAM_results.xlsx) · [Slides](paper/presentation/SEAM.pdf)

## Current study

The source covers five tasks. Five specialists arrive independently, each trained
from the same source. Within each backbone, all direct mergers use the same
checkpoints. SEAM protects directions used by the source, transports specialist
readouts into the merged feature coordinates, and fits their responses to text
anchors. Deployment uses a single model and one forward pass per trial.

| Question | Where to start |
| --- | --- |
| What enters a merge? | [Method and equations](paper/SEAM_Methodology.md) · [Merge implementation](experiments/gast_dual15/integration.py) |
| How are the experts trained? | [Training and hyperparameters](paper/reference/Training.md) · [Experiment guide](PAPER.md) |
| How do the results change over time? | [All six stages](paper/data/trajectory-notes.md) · [Final results and baselines](paper/SEAM_Experiments.md) |
| Which components matter? | [Factorial study](paper/SEAM_Factorial.md) · [Design discussion](paper/SEAM_Design_Discussion.md) |

The original experiment records use `gast_mean` for SEAM. The supplementary
`gast_cov` variant additionally uses activation summaries. The
[earlier calibration and replay proposal](EEG_Continual_Expert_Consolidation_Design_v1.md)
belongs to a separate study.

## Earlier work

The [LEAF directory](LEAF/) preserves the original model-merging prototypes and
their results. The current SEAM implementation lives in [experiments/](experiments/)
and uses the backbone code at the repository root.

<details>
<summary>Historical research notes, experiments and reproduction instructions</summary>

### Earlier consolidation experiments

- [Research recap](EEG_Expert_Consolidation_Research_Recap.md) and [method design](EEG_Continual_Expert_Consolidation_Design_v1.md)
- [Static merging on MI and emotion tasks](LEAF/runs/aligned_merge_v1/analysis/mi_emo_official_l2_groups.csv)
- [Four-expert, three-seed replication](LEAF/runs/continual_v12/stage_b_replication/order43/README.md) and [paired backbone/readout results](LEAF/runs/continual_v12/paired_arrival_order43/README.md)
- Experiment entry points: [single-expert readout](LEAF/continual_stage_a.py), [continual merging](LEAF/pilot_continual_stream.py), and [paired arrival experiment](LEAF/paired_continual_arrival.py)

### Code and experiment plans

- [LEAF implementation and setup](LEAF/README.md)
- [Model-merging experiment plan](LEAF_Model_Merging_POC_Plan.md)
- [Softmax-merging experiment plan](Model_softmax_merging_POC.md)
- Training and evaluation: [run_poc.sh](LEAF/run_poc.sh),
  [merge_poc.py](LEAF/merge_poc.py), and [eval_poc.py](LEAF/eval_poc.py)

### Recorded results

| Experiment | Artifacts | Report |
| --- | --- | --- |
| Five source datasets, seed 0 | [poc](LEAF/runs/poc/) | [Initial report](LEAF_Model_Merging_POC_Report.md), [softmax report](LEAF/runs/poc/Softmax_Merging_Experiment_Report.md) |
| Five source datasets, 3,000 steps per dataset, seeds 0–2 | [poc3k](LEAF/runs/poc3k/) | Aggregate `results_seeds.*` and `direct_results_seeds.*` in the artifact directory |
| Sixteen source datasets, seeds 0–2 | [poc16](LEAF/runs/poc16/) | [Three-seed report, including softmax merging](LEAF/runs/poc16/POC16_Three_Seed_Report.md) |

The repository includes result tables, run configurations, training histories,
metric arrays, figures, logs, calibration indices, and learned merging
coefficients. The small text prototypes and saved text readouts are retained
for reproducibility. Model checkpoints, raw EEG data, data caches, and Python
caches are excluded by `.gitignore`.

### Reproducing experiments

Follow [LEAF's setup instructions](LEAF/README.md), configure your dataset paths
in [configs/env.yaml](LEAF/configs/env.yaml), and download the released checkpoint
with `bash download_checkpoints.sh` from the `LEAF` directory. Existing reports
and run metadata retain the original machine paths and experiment dates.

For example, to run the five-dataset experiment in a new output directory:

```bash
cd LEAF
SEED=0 STEPS=3000 RUN=runs/reproduction/seed0 bash run_poc.sh
```

The script uses two GPUs by default. Training and inference require local
datasets and checkpoints; the committed tables, figures, and reports can be
inspected without them. Experiment-specific commands and settings are recorded
in the reports and run directories.

### Upstream source

`LEAF/` contains the upstream source at commit `1e03d69` with the local
model-merging changes and recorded experiments. It is included as ordinary
files so cloning this repository includes the implementation and results.
The upstream [CBCR License 1.0](LEAF/LICENSE) is preserved.

</details>
