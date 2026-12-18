# GAST figures and data

These figures use the locked final evaluation at revision 9ce5278 from the gast_dual15 and icml_strengthen15 experiments in clean-gast-dual15. Each backbone uses the same ten tasks and three training seeds (0, 1, 2). Balanced accuracy (BAcc) is the mean class recall. Each metric is computed within each seed, then averaged across seeds. The tables and endpoint error bars report the sample standard deviation across seeds (two degrees of freedom). These are descriptive summaries. Subject-level inference requires paired subject scores.

The five source tasks are MI_OpenBMI, MI_Cho2017, EMO_SEED_4_seg4, EMO_SEED_5_seg4 and SSVEP_OpenBMI. The five vertical models arrive in the order MI_BCIC_IV2a, MI_BCIC_Upperlimb, EMO_SEED_3_seg4, Workload and ADHD_AliMotie.

- Ten-task integration averages BAcc equally across the same ten tasks at every stage (k = 0 through 5), including future tasks. For each backbone, one bar chart shows all six stages and a second chart shows the endpoint.
- Retention averages BAcc equally across the five original source tasks (k = 0 through 5).
- Plasticity measures BAcc on the task whose vertical model has just arrived (k = 1 through 5).
- Forward transfer averages the BAcc difference from the same-seed Source0 model across tasks whose vertical models have yet to arrive (k = 0 through 4). Joint has access to all ten tasks during training.
- Backward transfer averages the change in BAcc since first arrival across earlier arrivals (k = 2 through 5). The current arrival and the five source tasks are excluded.
- Transfer is expressed in percentage points. The evaluated subset changes across stages, so even a fixed model can have different average scores. Backward transfer for the two fixed models, Source0 and Joint, equals zero at every eligible stage.
- The six-model ensemble and three routers were evaluated only at k = 5. They have endpoint measurements for ten-task integration, retention and plasticity. Gaps indicate unavailable measurements.

The file locked-trajectories.csv contains results for each seed and stage. The file locked-trajectories.json also contains means, sample standard deviations and stage availability. The files locked-main.csv and locked-results.json contain the locked endpoint results and related comparisons.

## Figure 3 supplement

The figure adds WUDI and JNSP to the comparison with GAST-Mean, Task Arithmetic, TIES, DARE-TIES, TSV-Global and Joint. For each new method, stage 0 is the original source. Stages 1–4 are direct evaluations on the same test rows using only the specialists that have arrived by each stage. Stage 5 uses the previously recorded endpoint. The [evaluation protocol](../../worktrees/clean-gast-dual15/experiments/baselines15/STAGES.md) documents the order and reproduction commands.

- [Main figure](../figures/results/fig3-continual-merging.pdf). Rows show ten-task mean, five-source mean and mean over all arrivals so far. The last row starts at stage 1 because the source has no arrivals. The evaluated task set for this row grows at each step.
- [Supplement](../figures/results/fig3-transfer.pdf). Rows show the newest task alone, forward transfer and backward transfer. Joint sees all tasks during training and is excluded from both transfer panels. Its newest-task score is a reference.
- Lines show means across three training seeds. Shading for GAST-Mean, WUDI and JNSP shows ±1 sample SD across seeds. The y-axis scales vary by panel. The shaded regions describe training variation on fixed test cohorts.
- [Stage summary](fig3-ten.csv) reports ten-task BAcc in percent. Normalized AUC averages the five trapezoids of unit width per seed. [All metrics](fig3-trajectories.csv) and [task-level scores](fig3-per-task.csv) include individual seeds. Only forward and backward transfer are measured in percentage points.
