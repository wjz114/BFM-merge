# LEAF_Enhanced in the GAST pipeline

See the [fixed comparison](PROTOCOL.md). Results use the original self-supervised LEAF initialization and the enhanced single causal tower with the existing spectral GAST head and MPNet text anchors. This is an encoder substitution experiment. The separate Qwen3 training recipe and its 14-task reference results do not enter the comparison.

## Findings

The enhanced single tower is the lower-cost option for GAST-Mean. Its endpoint accuracy varies more across seeds and the mean gain is tiny. Keep the original LEAF for the main paper comparisons. A replacement would require running the comparison methods on the same new specialists.

All 15 native final datasets use the original partitions, 49,194 trials per seed. The eight blind evaluations overlap these datasets. Metrics are equal-task means in percent over seeds 0–2, with sample SD across training seeds. Deltas are computed before rounding. Both models use the source plus the five independent specialists at the endpoint.

| Metric | Original LEAF | Enhanced encoder | Difference (pp) |
|---|---:|---:|---:|
| Ten tasks before merging | 47.15 ± 1.35 | 46.29 ± 0.94 | −0.86 |
| Ten tasks after merging | 54.77 ± 0.40 | 54.84 ± 1.30 | +0.07 |
| Five source tasks after merging | 51.40 ± 0.41 | 50.88 ± 1.53 | −0.51 |
| Five arrivals after merging | 58.14 ± 1.21 | 58.79 ± 1.10 | +0.65 |
| Five separate specialists on own tasks | 61.46 ± 0.92 | 61.58 ± 0.95 | +0.12 |
| Ten-task normalized trajectory AUC | 49.96 ± 0.90 | 49.72 ± 0.69 | −0.24 |
| Five OOD tasks | 52.91 ± 0.29 | 52.53 ± 0.43 | −0.38 |
| Eight blind Left/Right tasks | 58.47 ± 0.35 | 58.10 ± 0.48 | −0.37 |

The paired ten-task differences were +0.84, +0.40 and −1.03 pp. These results establish neither superiority nor statistical equivalence. An exploratory breakdown shows that ADHD (+4.41 pp) accounts for more than the entire mean gain. Over the remaining nine datasets the enhanced encoder scores 52.42% versus 52.84% for the original. SEED-4 falls by 2.79 pp. Both OOD and blind scores decrease in each seed. These are repeated evaluations on previously used test partitions.

| Cost | Original LEAF | Enhanced encoder |
|---|---:|---:|
| Folded deployment tensors, decimal MB | 83.23 | 44.66 |
| Seed 0 training cache preparation, s | 47.50 | 33.68 |
| Seed 0 fitting, source plus five specialists, s | 61.85 | 46.17 |
| 4 s input, batch 1, ms | 10.66 | 7.39 |
| 4 s input, batch 64, ms | 31.14 | 8.78 |
| 10 s input, batch 1, ms | 11.33 | 7.73 |
| 10 s input, batch 64, ms | 65.69 | 9.45 |

All six replayed dual checkpoints matched their archived seed-0 hashes. The enhanced runs took 47.07 s on average for fitting alone. At batch 64, changing only the original tokenizer to fused convolution reduced the median to 12.71 ms for 4 s trials and 12.59 ms for 10 s trials. This diagnostic attributes part of the batch speedup to implementation. Single-trial latencies of the fused dual model were 10.76 and 11.39 ms.

## Reproduction

Use the GAST Python environment from this directory. The first two lines can run concurrently on two GPUs. Wait for both to finish before evaluating. The dual training replay is a timing and reproducibility control. Final dual scores come from the [released evaluation](../gast_dual15/results/final/leaf.json).

```sh
CUDA_VISIBLE_DEVICES=0 python -u -B experiment.py single 0 2
CUDA_VISIBLE_DEVICES=1 python -u -B experiment.py dual 0 && CUDA_VISIBLE_DEVICES=1 python -u -B experiment.py single 1
CUDA_VISIBLE_DEVICES=0 python -u -B benchmark.py
CUDA_VISIBLE_DEVICES=0 python -u -B evaluate.py
python -B summarize.py
```

Fitting uses the original training routine and selects model snapshots on validation only. The first ten blocks run on native 4 or 10 second inputs. The adapted top two layers use the original causal LoRA implementation. Construction consumes the original mask adapter initialization draws so causal adapter and head initializations match. The enhanced path uses full FP32 convolutions after default reduced precision exceeded the original parity tolerance on synthetic inputs. The released dual-branch training and replay use the original convolution settings.

The [evaluation manifest](results/manifest.json) records the input and code hashes. The [task scores](results/task_scores.csv) and [summary](results/summary.json) use confusion counts and equal task weighting. The [benchmark](results/benchmark.json) records all synchronized forward times and folded deployment tensor counts. Checkpoints stay in the ignored outputs directory.

## Timing conditions

One NVIDIA RTX PRO 5000 Blackwell, FP32 convolution for all inference variants, eager evaluation, synthetic EEG already on device. Time the complete path from the EEG tensor to logits, including spectral features, with 12 warm-up iterations per variant and 36 timed calls each in rotating order. Report median milliseconds per batch. Data loading, host transfers and text generation are excluded. Both variants reuse cached prompt embeddings. The dual-fused diagnostic replaces only the original tokenizer implementation with the equivalent fused convolution. The maximum absolute logit difference on these synthetic inputs was below 0.000004. No accuracy evaluation was run for that implementation-only diagnostic.

For training, measure feature preparation separately from fitting. The latter includes validation and saving weights. Seed 0 uses two GPUs of the same model, one for each architecture. Cache times include file I/O and can vary with filesystem caching. The reduced number of adapted layers also reduces the number of trainable parameters, so the experiment measures the overall encoder substitution.
