# Clean-Tower continual EEG experiment

Base commit 1e03d69. The official self-supervised Tower SHA-256 is bd5c29ddc047d0765fe72cbd4ee5e95b2bba37dd8632c2bfd31185fc010163ee. Load all Tower keys strictly. The release documents label-free reconstruction. Its public training guide does not enumerate individual recordings. The zero-exposure claim covers this experiment's supervised stages. [LEAF pretraining](https://leaf-bci.github.io/docs/pretraining.html)

## Population and access

The five source tasks, seven arrivals in main order, four external tasks and native label order are defined in data.py. The seven include five-class covert Speech per Gates 1–4. Report both the primary 12-task oracle and supplementary 11-task oracle omitting Speech. Each oracle trains centrally from the clean Tower and sees identical updates per dataset. Experts start independently at the selected Source_0 and access only their own training split. Integration receives model parameters and text, with zero EEG trials and zero labels. Validation scoring runs outside integration. Reverse the entire main order for the second sequence.

Use the repository's predefined SEED and ADHD folds, per-subject Speech boundaries 250/300, and published subject boundaries with every fifth pre-test trial assigned to validation. Preserve all three HighGamma labels. Fixed task prompts and MPNet text embeddings are shared by all models. The ShanghaiU builder subtracts one from raw IDs and documents Left/Right, in conflict with tasks.yaml. The acquisition paper confirms the builder order below. Weibo has ten subjects and the published evaluator pools all ten. Use the study-defined 5:5 subject split below. [LEAF held-out datasets](https://leaf-bci.github.io/docs/datasets/held-out.html)

## Gate 1

First candidate freezes the released Tower and caches both token branches at all windows (16 tokens for four seconds and 40 for ten). Train a single cross-attention layer with centered class directions as queries and independent binary compatibility logits. Compare with the original four-layer FiLM Q-Former and cosine softmax, randomly initialized on exactly the same Tower tokens, sample stream, candidate labels, task instructions and budget. A second architectural candidate can expose second-order token features if first-order evidence is insufficient. Freeze candidate selection exclusively on seed 0 development data.

Initial budget is 384 balanced minibatches of 48 trials per dataset, round robin tasks, uniform classes with replacement. AdamW, learning rate 0.0005, weight decay 0.01, evaluate after 96, 192 and 384 rounds. Select maximum macro dataset BAcc, earlier on tie. Compare macro against original with a zero-point parity margin and disclose individual source outcomes. For every expert compare directly with Source_0 on identical validation examples. Require positive paired lower 95% bootstrap bound for each gain. Use subject clusters where available and disclose trial-level uncertainty for flattened predefined folds where subject IDs cannot be recovered.

## Gates 2 and 3

For each arrival and reversed order store task BAcc, per-class recall, counts, source retention, earlier-task forgetting and the change over immediately preceding state. Relative recovery equals gain above source divided by the corresponding expert or joint gain, undefined for nonpositive denominators. Measure IV2a foot recall before and after HighGamma and around IV2a entry. Score the same fine-emotion trials with coarse labels and conditional negative-class predictions before and after SEED-3. Track four external MI development curves with frozen readouts.

Compare uniform and blockwise weight averaging, task arithmetic, independent patches, and semantic integration. Candidate mechanism projects expert update evidence using shared text directions. Fix data access, parameters, metadata shape and precision across true, orthogonal task-ID, permuted cross-expert alignment, and manual synonym/valence orthogonal controls. Keep evaluation labels and expert weights identical. Report per-arrival transmitted, cumulative retained, shared base, deployed and peak working bytes. Select a candidate with positive absorption, report tradeoffs, and require a real-anchor advantage over all controls for a language-specific claim.

## Gate 4

After Gates 1–3 pass, LOCK.md must specify code, inputs, orders, budgets, models, thresholds, text cache, selection and every seed/test command. Complete independent runs for seeds 0, 1 and 2. Evaluate final fixed artifacts together in one official-test pass. Report negative results and preserve the test partitions while development gates remain open.

## Method sources

Class queries pool evidence from local features in [Query2Label](https://arxiv.org/abs/2107.10834). Independent logistic matching and dense local representations motivate our EEG readout. [SigLIP 2](https://arxiv.org/abs/2502.14786). Subspace interference and low-rank update compression motivate testing language-aligned transport against parameter-only controls. [Task Singular Vectors, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Gargiulo_Task_Singular_Vectors_Reducing_Task_Interference_in_Model_Merging_CVPR_2025_paper.html)

## Development decision after the second-order screen

The variance head passed six expert comparisons. Speech improved 3.11 points but its subject-paired 95% interval crossed zero. Before further evaluation, define a synchronized-branch candidate which retains four ordered temporal bins and the off-diagonal covariance of 32 shared projections under class attention. This tests whether averaging unordered Tower windows removed discriminative speech timing. Use the existing sampling, budget, source macro and seven paired gates. Develop on the same folds, so bootstrap intervals describe selected development models and do not establish independent confirmation.

ShanghaiU acquisition labels are 1 for left and 2 for right. The builder subtracts one. [Ma et al., Trial data](https://pmc.ncbi.nlm.nih.gov/articles/PMC9436944/)

At user direction, before any Weibo model scoring, assign S01–S05 to development and S06–S10 to final testing. Keep whole subjects together. Report each of the five development subjects as well as pooled BAcc. The five-person final is study-defined. LEAF's public evaluator pools ten participants and has no separate development set.

The ordered-window model again passed six expert gains. The next candidate adds a deterministic spectral evidence path to the language head, beside the frozen Tower output. Each trial contributes six within-trial frequency-band covariance descriptors including channel log power. Attention over the bands lets labels select distributed spatial evidence lost in a pooled Tower representation. Normalize each trial separately and fit all trainable parameters on the same balanced stream as before. All transfers retain the same architecture and frozen Tower.

## Integration rule fixed before trajectory evaluation

Use the spectral architecture that passed Gate 1. Each expert transmits its learned head once. The Tower stays frozen and the server receives no recordings, labels, activations or validation predictions. On non-text-conditioned parameters, take the arithmetic mean of source and seen experts. On a matrix that acts on a class query, extract the expert's update evaluated on its own class directions. Source directions have zero target update. Solve the ridge system on the supplied cross-expert Gram matrix with diagonal penalty 0.1, then lift each coefficient through its own correct class key into one deployment matrix. Controls share the physical local writes and reads, the diagonal within-task Gram blocks and tensor shapes. Only the off-diagonal relations change. Task ID separates all task spaces. Permute whitened class axes within each task for shuffled relations. Manual relations encode identical labels and the specified valence hierarchy in a seeded orthogonal basis. Report both orders. Primary semantic contrast is final 12-task macro BAcc (endpoints of order-invariant rules count once). Positive absorption means positive mean immediate arrival gain in both orders. Report individual reversals and source cost.
