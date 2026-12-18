# GAST paper

Start with the [English ICML outline](GAST_ICML_Outline.md) for the current argument, section plan and proposed figures. Follow the [current baseline policy](../AGENTS.md#gast-baseline-comparisons) when preparing comparison tables.

## Paired code revision

This manuscript snapshot on `main` uses LEAF branch `paper/gast-icml` at
`1fd04792574b87a39b0a6f2bc8619ab22d291ef9`. The original locked evaluation
is tagged `gast/locked-3backbone` at `9ce5278`.
Keep this repository at `paper/` beside `worktrees/clean-gast-dual15/`.
The policy and two historical citations link to the workspace's `AGENTS.md`
and `research-notes/`. See the
[code guide](../worktrees/clean-gast-dual15/PAPER.md) for table regeneration.

## Writing documents

| Document | Use it for |
|---|---|
| [Methodology](GAST_Methodology.md) | Sections 2–3, notation, derivations, module settings and consolidation sequence |
| [Experiments and results](GAST_Experiments.md) | Sections 4–5, datasets, training, baselines, Tables 1 and 3, Figures 3–5, and uncertainty |
| [Factorial ablation](GAST_Factorial.md) | Table 2, paired effects and interactions |
| [Design discussion](GAST_Design_Discussion.md) | Motivation, alternatives, contradictory findings and limits on claims |

## Main paper

| Section | Figures and evidence |
|---|---|
| Method | [Training](figures/methods/training.pdf) · [Arrivals](figures/methods/sequential-arrivals.pdf) · [Language alignment](figures/methods/language-alignment.pdf) · [Merge](figures/methods/merge-step.pdf) |
| Table 1 | [Original locked results](data/locked-all-methods.csv) · [WUDI and JNSP](data/wudi-jnsp-final.csv) · [Per-task scores](data/wudi-jnsp-per-task.csv) |
| Table 2 | [Factorial report](GAST_Factorial.md) · [All eight configurations](data/factorial-cells.csv) |
| Semantic fit | [All 14 arrival classes](figures/results/semantic-class-errors.pdf) · [Class errors](data/semantic-class-errors.csv) · [Head errors and EEG scores](data/semantic-alignment.csv) |
| Table 3 | [Deployment storage estimates](data/storage.csv) |
| Figure 3 | [Continual merging](figures/results/fig3-continual-merging.pdf) · [Ten-task scores and AUC](data/fig3-ten.csv) · [Per-task scores](data/fig3-per-task.csv) |
| Figure 4 | [Expert corrections](figures/results/fig4-expert-recovery.pdf) · [Paired counts](data/fig4-expert-recovery.csv) · [Semantic kernel](data/fig4-anchor-similarity.csv) |
| Figure 5 | [Paired trial densities across five arrivals](figures/results/fig5-response-geometry.pdf) · [Per-seed margins and specialist agreement](data/fig5-response-checks.csv) |

## Supplement

- [Three-class response geometry for Upper Limb and SEED-III](figures/results/semantic-alignment.pdf)
- [Response maps for all five arrivals](figures/results/arrival-response-maps.pdf) · [CBraMod preview](figures/results/arrival-response-maps-cbramod.png)
- [UMAP of GAST features across ten tasks](figures/results/umap-tasks.pdf) · [Reproduction](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/README.md#trial-maps)
- [Transfer curves](figures/results/fig3-transfer.pdf) · [Stage metrics](data/fig3-trajectories.csv) · [Definitions](data/trajectory-notes.md)
- [Factorial effects and intervals](data/factorial-effects.csv)
- [Participant analysis by backbone](figures/statistics/primary_forest.svg) and [by task](figures/statistics/dataset_forest.svg) compare GAST-Mean with semantic KRR.

The [locked summary](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/results/summary.json) at 9ce5278 covers 21 methods. The [WUDI and JNSP report](../worktrees/clean-gast-dual15/experiments/baselines15/final/README.md) documents the additional final evaluations. Keep development sweeps separate from published-method comparisons.

Figures and experiment exports are snapshots. The audit scripts update sensitivity and storage through links at their original paths.

## Evidence for writing

- Use the [locked three-backbone results](../worktrees/clean-gast-dual15/experiments/icml_strengthen15/README.md) for the main results and the [participant analysis](../worktrees/clean-gast-dual15/experiments/subject_stats15/README.md) for uncertainty.
- Use the [final factorial protocol](../worktrees/clean-gast-dual15/experiments/baselines15/factorial/PROTOCOL.md) and [per-task scores](data/factorial-tasks.csv) for Table 2.
- Check [sensitivity calculations](data/sensitivity.csv), [storage estimates](data/storage.csv) and [figure definitions](data/trajectory-notes.md) before drafting captions.
