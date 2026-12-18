# Frozen clean-Tower protocol

Frozen 2026-11-27 in research/clean-semantic-16 before final training or scoring. Base repository commit 1e03d69. The complete code, text, model configuration, input inventory and 56 development-cache hashes are pinned in locked_files.json. Its SHA-256 is b13b3a86111d8eadd20371711003c0f8d059be18a138a0926731c090268f811c. The self-supervised checkpoint hash is recorded in PROTOCOL.md and checked at runtime.

## Seed 0 development decision

Select the spectral covariance path with independent compatibility logits and the language Gram ridge merger. Source macro 52.17% versus Q-Former 39.20%. All seven paired development intervals have positive lower bounds. The semantic merger's average arrival gains are 20.34 and 18.44 points in main and reverse order. Its final 12-task macro is 52.45%, versus task ID 46.32%, shuffle 41.71% and manual 43.82%. Sources end at 49.93%. The independent-patch reference reaches 59.34%. No official metric entered this choice. The final test can falsify the advantage.

## Fixed training, integration and access

Use all dataset identities, orders, native labels and access rules in data.py and PROTOCOL.md. Include Speech as the seventh arrival and both centralized oracles. Weibo development uses S01–S05, study final S06–S10. Use released MPNet vectors and the same fixed task prompt and raw trial stream throughout. Freeze both Tower branches. For the selected head use centered class keys, single-layer temporal attention with log variance, and six Hann-windowed cross-spectral correlation and log-power descriptors with class-to-band attention. Speech retains its original nominal 256 Hz in the spectral path. Other datasets use 200 Hz. Dimensions and initialization are pinned in train.py and spectrum.py.

Use 384 balanced updates of 48 per dataset, round-robin dataset order, AdamW with learning rate 0.0005 and decay 0.01. Compare rounds 96, 192 and 384 on validation task-macro BAcc, with earliest tie. Release one source checkpoint and train each same-architecture expert independently from it. Centralized oracles start from the clean Tower. Use zero EEG at integration. On language-conditioned matrices solve the cross-expert Gram system with 0.1 ridge. Average all other updates including source. Run all eight methods in both orders. Preserve the same weights, float32 payloads, local probes, correct readouts and solver dimensions for the four relationship conditions.

## Final commands

From this experiment directory run each of the following. The seed jobs can run concurrently.

```sh
python -B locked_run.py --gpu 0 --seed 0
python -B locked_run.py --gpu 1 --seed 1
python -B locked_run.py --gpu 2 --seed 2
```

Each seed independently reruns the source Q-Former, spectral source, seven experts, 11/12-task oracles and all development trajectories. The final evaluator verifies all releases and the lock, then reads each final dataset for the three seeds in one campaign.

```sh
python -B official.py --gpu 0
```

Report equal-weight dataset macros, per-task BAcc and per-class recalls, mean and sample SD across training seeds, and byte counts. Retain stage-specific results for both orders. Use the independent patch on its own known task as the specialist reference. Relative recovery is undefined when its reference's gain above Source_0 is nonpositive. Negative fine-emotion predictions are restricted to negative classes. Coarse valence uses log-sum-exp of negative evidence plus the neutral and happy logits. The four OOD trajectories are descriptive and use no OOD training.
