# GAST paper checkout

Use `paper/gast-icml` for the code that accompanies the manuscript. The annotated
tag `gast/locked-3backbone` points to the original three-backbone evaluation at
`9ce5278`. The manuscript repository records the full code revision in its README.

| Location | Role |
|---|---|
| [gast_dual15](experiments/gast_dual15/) and [icml_strengthen15](experiments/icml_strengthen15/) | Original releases and evaluation records |
| [baselines15](experiments/baselines15/final/README.md) | WUDI and JNSP final comparisons. The development sweeps are exploratory. |
| [factorial](experiments/baselines15/factorial/PROTOCOL.md) | Factorial ablation and task-level analyses |
| [subject_stats15](experiments/subject_stats15/README.md) | Paired uncertainty estimates on the original participants |
| [leaf_enhanced15](experiments/leaf_enhanced15/README.md) | Separate development pilot |

## Rebuild aggregate tables

Keep the code at `worktrees/clean-gast-dual15/` and the manuscript at `paper/`
under the same workspace root. Run these commands in a disposable copy because
they rewrite reports in both checkouts. They use the saved aggregate records.

```sh
cd worktrees/clean-gast-dual15/experiments/baselines15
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
the private inference outputs. The paper repository includes the aggregate CSVs.
