# Reproduction

From this directory run `python -B run.py leaf cb --gpu 0` and `python -B run.py reve --gpu 1`. Completed shards are reused if seals agree. Then run `python -B factorial_stats.py` to produce the paper tables. `python -B plot_geometry.py` writes a LEAF-style geometry diagnostic under `results/geometry/`. The current measurement does not show semantic regression tightening class clusters, so it is not a paper figure. The optional `python -B plot_bars.py` writes historical ablation charts to `alternate/`. `python -B plot_motor.py` writes an IV-2a confusion analysis that is not used in the paper.

## Figure 4

Run `python -B paired_recovery.py leaf cb reve --gpu 1` to score the existing five arrivals in their original final row order. The script verifies the factorial hashes and all 225 native confusion matrices. For each class and seed, a 32-bin histogram stores joint correctness for source, independent expert, 000, 100 and 111 in order from least to most significant bit. Bins with index 2 modulo 4 are source errors corrected by the expert. All matched predictions are aggregated before saving.

Run `python -B plot_recovery.py` from this directory to rebuild the paper CSVs and vector and raster figures from the saved histograms and text bank. The historical motor diagnostic now writes to `alternate/`.

## Trial maps

Rebuild Figure 4 first. Use the same Python environment with umap-learn 0.6.0 (legacy layout). Run the following from this directory.

```bash
python -B extract_arrivals.py leaf cb reve --gpu 1
python -B project_arrivals.py leaf cb reve
python -B plot_arrivals.py
```

Extraction checks all 225 final confusion matrices and the class-specific joint correctness counts from Figure 4. The renderers check the sealed hashes, class order, matching labels, trial counts and per-seed balanced accuracy. Keep all per-trial arrays and projection caches local in results/maps.

**Main Figure 5.** For each trial, subtract the largest incorrect-class logit from the true-class logit. Divide both margins by the specialist's root mean square margin for that task, backbone and seed. Use all trials across the three backbones and three seeds. For display, apply asinh to both axes and smooth the 300 by 300 paired histogram with a Gaussian of standard deviation 0.095 in display coordinates. The axes span −2.55 to 2.55 after transformation and include all observations. Tick labels are in normalized margin units. The CSV reports mean absolute discrepancy before asinh, native top-class agreement and Euclidean distance after centering each logit vector within trial. Average these quantities within each task, backbone and seed before averaging the 45 groups equally.

**Supplementary response maps.** Each row fits UMAP once on four matched sets of centered native class logits, concatenating all three seeds per trial. Use Euclidean distance, 30 neighbors, minimum distance 0.25 and random state 42. Retain all trials up to 1,800 per task. For SEED-III, draw 1,800 trials without replacement using NumPy default_rng(42) with the same row indices on each backbone. Use a Gaussian with standard deviation 2.9% of the largest coordinate range across a row on a 375 by 275 grid. The specialist stars mark the average projected position by true class. Both figures draw contours at 6%, 20%, 45% and 75% of the panel peak. Their density color exponents are 0.52 and 0.62, respectively.

**Ten-task feature atlas.** Run `python -B extract_maps.py leaf cb reve --gpu 0`, `python -B project_maps.py leaf cb reve` and `python -B atlas.py`. The atlas uses cosine distance on concatenated normalized features with the same UMAP settings. It samples 240 trials within each dataset, starting with SEED-III. The historical SEED-III-only renderer `python -B plot_maps.py` writes to alternate/seed-only.

## Semantic regression in three REVE-base sessions

The [cluster figure](../../../paper/figures/results/semantic-clusters.pdf) compares the matched no-regression ablation (`011`), SEAM (`111`) and the task specialist. Both merged models use protection and transport. The separately evaluated no-regression ablation averages the transported text-conditioned weights.

Use the saved REVE arrival cache from the trial maps and the original local subject map. Run the following from this directory.

```sh
CUDA_VISIBLE_DEVICES=0 python -B extract_cluster_control.py
python -B plot_session_geometry.py
```

Extraction checks both weight sets against the factorial manifest and verifies all 18 native confusion matrices across three tasks and three seeds. It also checks full-model logits against the original cache. Keep `results/maps/reve_without_semantic_fit.npz` local.

The three examples retain the original participants and every trial in each session. Average the class logits across seeds 0–2, then project all three methods onto the same two principal axes of the specialist's class means. Stars mark those means. Each row uses one scale. The Gaussian KDE uses a bandwidth factor of 0.42 for all classes. Each class density is normalized by its peak and blended with the other classes independently of drawing order. These panels illustrate individual sessions. The [factorial table](../../../paper/data/factorial-effects.csv) reports the aggregate comparison.

## Language alignment under alternate instructions

From this directory, run these post hoc diagnostics with the locked checkpoints and original text bank.

```bash
python -B probe_language.py
python -B test_wordings.py leaf cb reve --gpu 0
python -B audit_language.py
python -B plot_language.py
```

The probe reconstructs and fingerprints cells 011 and 111. The protection and transport operations are fixed. The only changed weights are text-conditioned head matrices. The third control is the existing GAST shuffled-correspondence solve. Only the original family instruction enters the merge. Each arrival task is then queried with its full archived instruction list, keeping candidate names and order fixed. There are 35 task–instruction pairs including the five original instructions. Files under results/maps store response vectors, per-class diagnostics and final EEG confusion counts.

For each anchor, concatenate the changes in all text-conditioned matrices applied to the anchor. The matched reference is the same-wording specialist response in merged coordinates, minus the source response. For direct paths apply the locked transport to the specialist output before subtracting the source. Other text-conditioned matrices use identity transport. Compute the Euclidean norm of the discrepancy divided by the reference norm in the original dimension. The audit recomputes every discrepancy from stored vectors. It also reconstructs balanced accuracy from the confusion counts and exports the task–instruction summaries to the paper folder. Average paraphrases within task before averaging tasks, seeds and backbones.

Both three-class arrivals are shown in the figure. For each backbone, seed and task, the three original specialist targets define an affine plane. Subtract their centroid and divide by their root mean square radius. The horizontal coordinate follows the first to third target, and the vertical points toward the second. Use this same orthonormal projection and scale for all models and wordings in the run. The stars are the mean canonical target positions across nine runs. Each class contributes 81 alternate responses per panel. Solid triangles connect class means. The ideal panel uses the transported specialist targets for each alternate wording, with no merge applied to those responses. It illustrates the regression objective. It is not a deployable checkpoint. No EEG points or class labels from test trials are used to draw the triangles.

### All arrival classes

Run `python -B plot_class_errors.py` after the language audit. It reads the per-class errors in `results/maps/language.csv` and checks their class means against the published task and instruction rows. It writes `semantic-class-errors.csv` and the matching PDF, SVG and PNG. These reuse the same 864 paired alternate-instruction responses.

For each class and method, draw a point at radius one minus the average relative error. One radius is the distance from a zero update (source) to the exact specialist response. The displayed distance to the star therefore equals the full-space mean relative error. All radii use the same scale. The angles only separate the class names. Arrows compare 011 and 111 on matched inputs. Quotes show one archived wording per task. All alternative wordings enter the corresponding means.
