# ICML Strengthening Confirmation (`icml_strengthen15`) at `891d220`

This pre-registration locks three structural ICML strengthening modules on top of the sealed `gast_dual15` dual-backbone confirmation (`2f3cab4` / `891d220`) **prior to fitting `REVE-base` seeds `0, 1, 2` under the locked protocol and prior to any `final` split evaluation**:

1. **Third EEG Foundation Model Family (`reve`)**: NeurIPS 2025 `REVE-base` (`69.2M` parameters, `22` RMSNorm+GeGLU Transformer layers, 4D Continuous Fourier 3D-Electrode-Coordinate Attention, pretrained on 92 datasets / 60,000 hours; 100% native EEG input with zero external FFT or covariance features).
2. **Proposition 1 & LayerNorm Equivariance Corollary (`gast_cov`)**: Privacy-safe rank-32 centered activation covariance sketches (`0` raw EEG trials stored, `0 B` extra deployed model parameters) closing the isotropic $\Sigma_x = I$ ceiling across all three backbones (`leaf`, `cb`, `reve`) with zero per-backbone hyperparameter tuning.
3. **ID-Free Multi-Patch Automatic Routing & 6-Model Output Ensemble vs. Single Consolidated Model (`routers`)**: Zero-retraining comparison of a `6`-model specialist bank (`[source, *5 specialists]`) under `ensemble_6x`, `router_max_prob`, `router_max_margin`, `router_min_entropy`, and `router_prompt_sim` against single folded `GAST` / `GAST-Cov` models across all 15 tasks, `8`-dataset `Protocol-Blind LR`, and shared-vocabulary `'Left/Right/Foot'` protocol collisions.

Existing `experiments/gast_dual15/` files, checkpoints, banks, and release manifests remain **100% read-only and unmodified**.

---

## 1. Cohorts, Split Digests, and Execution Rules

- **Identical partitions**: Uses `experiments/gast_dual15/split_sha256.json` and `cohort_sha256.json` verbatim. Every HDF5 read verifies `row_sha(blocks) == manifest` before tensor construction.
- **Hardware & environment**: `/home/jingzhou/miniconda3/bin/python`; strictly bind physical `GPU 0` or `GPU 1` (`CUDA_VISIBLE_DEVICES` in `{'0', '1'}`). Frozen lower-layer features reside in CPU fp16 RAM during each process and are never persisted as raw split caches on disk.
- **Pre-final seal**: Complete all `reve` 3-seed training, all 3-backbone × 3-seed covariance sketches, unit tests (`tests/test_icml_strengthen15.py` and `tests/test_gast_dual15.py`), and complete `val` (`dev`) evaluations, then commit `release_strengthen.json` before invoking `eval-final`. Each `(module, track, dataset)` final scoring unit creates an atomic `.claim` file and cannot be re-run.

---

## 2. Module A — Third Backbone (`REVE-base`, 69.2M, Native Zero-FFT)

- **Pretrained checkpoints**:
  - `REVE-base`: `/home/jingzhou/data/NeuroRSI/reve_assets_v1/base/model.safetensors`, `SHA256 = 8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe`.
  - `RevePositionBank`: `/home/jingzhou/data/NeuroRSI/reve_assets_v1/positions/model.safetensors`, `SHA256 = 4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13`.
  - 65-electrode coordinates mapped from `LEAF-ch65.json` (`exact` name match first, case-insensitive fallback e.g. `Fp1 -> FP1`).
- **Architecture**:
  - Native patch unfolding (`patch_size = 200`, `overlap_size = 20`, `step = 180` at `200 Hz`) + 4D Fourier & MLP coordinate embedding + frozen Transformer `layers[0..19]` (`eval` mode, `bfloat16` autocast, cached in CPU fp16 RAM).
  - Trainable `TopReveLoRA` on `layers[20..21]`: LoRA (`LoRAMatrix`, Kaiming `A`, zero `B`) on `to_qkv`, `to_out`, `ff_w1` (GeGLU), and `ff_w2`; `rank = alpha = 16` for `source` and specialists, `rank = alpha = 32` for `joint10`. Verify fp32 zero-LoRA parity `< 1e-4` against original `REVE` `layers[20..21]` prior to training.
  - Readout head: `CBraModSemanticHead(n_ch=65, d_in=1024, h=128, d_sp=32)` (`512` temporal mean + `512` temporal log-variance per electrode; zero external FFT or handcrafted features).
- **Training & consolidation**:
  - Identical optimization schedule to `gast_dual15`: `AdamW(weight_decay=0.01)`, `384` rounds, `48` balanced samples per task per round with rotating remainder, synchronous `sum(loss)/len(tasks)` step, `head lr = 5e-4`, `LoRA source & joint10 lr = 5e-4`, `LoRA specialist lr = 3e-4`, snapshot best own-task equal-weight validation BAcc at rounds `{96, 192, 384}` (earliest tie).
  - Identical weight-only consolidation rules to `cb` via `gast_dual15.integration.merge('cb', ...)` across all 12 methods (`arithmetic`, `ties`, `dare_ties`, `tsv_global`, `blockwise`, `naive`, `no_transport`, `gast_mean`, `gast_tsv`, `gast_task_id`, `gast_shuffle`, `gast_manual`) plus `gast_cov`, evaluated at `k = 1..5` (`gast_mean`, `gast_tsv`, `gast_cov` trajectories) and `k = 5` (all methods), verifying `max_order_diff == 0` under reversed arrival order.

---

## 3. Module B — Proposition 1 & LayerNorm Equivariance (`GAST-Cov`)

- **Checkpoints**: Reuses exact sealed `gast_dual15/outputs/fit/{leaf,cb}/seed{0,1,2}/*.pt` (zero retraining) and `reve` `seed{0,1,2}` snapshots.
- **Privacy-safe centered covariance sketch**:
  - For `source` (across the 5 `SOURCE` `train` splits) and each arrived specialist $t$ (on its own `train` split), sample `min(512, N_train)` trials deterministically (`np.random.default_rng(seed)`), subsampling at most `2048` spatial-temporal tokens per forward batch.
  - For each linear input $X \in \mathbb{R}^{M \times d}$ to `Top-2 LoRA` weights and head bottlenecks, form centered sample covariance $\hat{\Sigma} = \frac{1}{M-1}(X - \bar{X})^\top(X - \bar{X})$, record `tr_mean = mean(diag(Sigma))` and top `rank = 32` eigen-factors $C = U_{32}\Lambda_{32}^{1/2}$ in `float16`. Store zero raw EEG trials, labels, or subject identifiers.
  - Reconstructed shrunk covariance: $\tilde{\Sigma}(\gamma) = (1 - \gamma) C C^\top + \gamma \cdot \text{tr\_mean} \cdot I_d$.
- **Unified zero-tuning merge equations (identical constants across `leaf`, `cb`, `reve`)**:
  1. **Linear `Top-2 LoRA` Gram Alignment** ($\gamma_{\text{lora}} = 0.10$, $w_0 = 1.5$, $\lambda_{\text{prior}} = 0.12$):
     With trace-normalized $\bar{\Sigma}_k = \tilde{\Sigma}_k(0.10) / \operatorname{mean}(\operatorname{diag}(\tilde{\Sigma}_k(0.10)))$, solve
     $$W^\star \Big(w_0 \bar{\Sigma}_0 + \sum_{t=1}^n \bar{\Sigma}_t + \lambda_{\text{prior}} s I\Big) = w_0 W_0 \bar{\Sigma}_0 + \sum_{t=1}^n W_t \bar{\Sigma}_t + \lambda_{\text{prior}} s W_0,$$
     where $s = \operatorname{mean}(\operatorname{diag}(w_0 \bar{\Sigma}_0 + \sum_{t=1}^n \bar{\Sigma}_t))$ and tasks are summed in canonical sorted order.
  2. **Interface-Aware Bottleneck Transport (Proposition 1 + Corollary 1)**:
     - Keep `GAST` Source-Null Protected TSV bottleneck weights $W_m$ identical to `no_transport`.
     - Across **strictly linear consumer interfaces** (attention $K, V$ consumers acting directly on $W x$ without intermediate `LayerNorm` — `leaf`: `head.project.weight -> head.attend.in_proj_weight` and `head.tower_head.tokens.weight -> head.tower_head.attention.in_proj_weight`; `cb` & `reve`: `head.tokens.weight -> head.attention.in_proj_weight`), pool trace-normalized $\bar{\Sigma}_{\text{pool}} = \frac{1}{n+1}(\bar{\Sigma}_0 + \sum_{t=1}^n \bar{\Sigma}_t)$ with $\gamma_{\text{bot}} = 0.15$ and compute closed-form anisotropic transport
       $$T_d^\star = \big(W_m \bar{\Sigma}_{\text{pool}} W_m^\top + 0.02 \cdot \operatorname{mean}(\operatorname{diag}(W_m \bar{\Sigma}_{\text{pool}} W_m^\top)) I\big)^{-1} (W_m \bar{\Sigma}_{\text{pool}} W_d^\top).$$
     - Across **`LayerNorm`-mediated direct readout interfaces** (`leaf`: `head.project.weight -> LayerNorm(96) -> head.bands.weight`; `cb` & `reve`: `head.spatial_proj.weight -> LayerNorm(32) -> head.spatial_readout.weight`), Corollary 1 dictates preserving scale-free isotropic transport `gast_dual15.integration.transport(W_m, W_d, ridge=0.02)`.
     - Downstream K/V alignment and open-vocabulary semantic KRR (`ridge = 0.1`) are identical to `gast_dual15`. Folded deployed parameter count is byte-for-byte identical (`+0 B` overhead).

---

## 4. Module C — ID-Free Multi-Patch Routers & 6-Model Ensemble (`routers`)

Evaluates the `6`-model resident bank $\mathcal{B} = \{M_{\text{source}}, M_1, \dots, M_5\}$ without dataset ID at inference across `leaf`, `cb`, and `reve` (`seeds 0, 1, 2`):
- **`ensemble_6x`**: Uniform mean of raw logits $\frac{1}{6}\sum_{m \in \mathcal{B}} z_m(x, \text{ctx})$ (`6x` forwards, full bank memory).
- **`router_max_prob`**: Selects $m^\star(x) = \arg\max_m \max_c \sigma(z_{m,c}(x, \text{ctx}))$ per trial (`6x` forwards).
- **`router_max_margin`**: Selects $m^\star(x) = \arg\max_m (p_{m,(1)}(x) - p_{m,(2)}(x))$ per trial (`6x` forwards).
- **`router_min_entropy`**: Normalizes $\tilde{p}_{m,c} = \sigma(z_{m,c}) / \sum_{c'} \sigma(z_{m,c'})$ and selects $m^\star(x) = \arg\min_m [-\sum_c \tilde{p}_{m,c}\log \tilde{p}_{m,c} / \log C]$ per trial (`6x` forwards).
- **`router_prompt_sim`**: Zero-data prompt router selecting the model whose training class-anchor set maximizes mean max-cosine similarity to test query class anchors (`1x` forward, full bank memory). Also evaluated on the `leaf` `'Left/Right/Foot'` protocol-collision pair (`MI_BCIC_IV2a` + `HighGamma3` using bank `[source, MI_BCIC_IV2a, HighGamma3]`) to quantify shared-vocabulary routing collapse.
