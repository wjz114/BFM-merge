# SEAM experiment guide

Start with the [paper index](paper/README.md), [tables](paper/data/) and
[figures](paper/figures/). Run the current study from the repository root.
The historical `LEAF/` subdirectory contains earlier experiments.

The primary method, SEAM (`gast_mean`), combines compatible checkpoints and task
text without EEG replay. The data access rules for training, merging and evaluation
are described in the [methodology](paper/SEAM_Methodology.md).
The original three-backbone evaluation is preserved at commit `9ce5278`.
The manuscript's earlier history joined the code at `269390c`.

| Location | Role |
|---|---|
| [gast_dual15](experiments/gast_dual15/) and [icml_strengthen15](experiments/icml_strengthen15/) | Original releases and evaluation records |
| [baselines15](experiments/baselines15/final/README.md) | WUDI and JNSP final comparisons. The development sweeps are exploratory. |
| [factorial](experiments/baselines15/factorial/PROTOCOL.md) | Factorial ablation and task-level analyses |
| [subject_stats15](experiments/subject_stats15/README.md) | Paired uncertainty estimates on the original participants |
| [leaf_enhanced15](experiments/leaf_enhanced15/README.md) | Separate encoder and timing comparison |

## Rebuild aggregate tables

Run from the root of this checkout. These commands use saved aggregate records
and rewrite the baseline report and paper CSVs in this checkout.

```sh
cd experiments/baselines15
python -B final_report.py
python -B -c 'import figure3; figure3.compute()'
cd factorial
python -B -c 'import plot_class_errors; plot_class_errors.measure()'
```

## Local data and tests

The participant map, individual confusion counts, bootstrap inputs, model
weights, EEG and caches stay local. Regenerating the map requires the processed
data and recording metadata described in [map_subjects.py](experiments/subject_stats15/map_subjects.py).
When restoring a clone, exclude these local files in Git before running the
participant pipeline. The factorial test imports the participant code.
Run from the code checkout with the study dependencies installed.

```sh
python -B experiments/subject_stats15/map_subjects.py
python -B -m unittest discover -s tests -p 'test_*.py'
python -B experiments/subject_stats15/test_subject_stats.py
```

Recomputing participant-level intervals and factorial statistics also requires
the private inference outputs. Aggregate CSVs are tracked under `paper/data/`.

The repository ignores new files in directories named `data/`. Git tracks edits
to existing tables. When adding a new aggregate table, review its contents and
stage that file explicitly with `git add -f -- paper/data/<filename>.csv`.

## Baseline comparisons

Select published methods before evaluation and use their published settings
or official defaults. Keep KRR combinations in internal ablations. Document
EEG interface and label adaptations, report all selected methods on matched
splits, and flag missing defaults. Limit comparisons to the tested settings.
See the [final baseline protocol](experiments/baselines15/FINAL.md).

## Development history

The [original protocol](experiments/gast_dual15/PROTOCOL.md) and the
[three-backbone extension](experiments/icml_strengthen15/PROTOCOL.md)
record the evaluation decisions. The [historical recap](EEG_Expert_Consolidation_Research_Recap.md) describes the earlier calibration and replay experiments.

### Pilot study

The pilot motivated a comparison of adaptation depths. The
[three-seed depth results](experiments/gast_dual15/README.md) document the
follow-up. The [pilot results](paper/data/details/pilot.csv) and [design discussion](paper/SEAM_Design_Discussion.md) summarize the seed 0 development run.
