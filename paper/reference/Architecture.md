# SEAM architecture and tensor shapes

[Writing index](../README.md) · [Merge derivation](../SEAM_Methodology.md) · [Training settings](Training.md) · [Every stored tensor](../data/details/tensor-inventory.csv)

**What changes across backbones?** The input to the classifier depends on the encoder. The same consolidation algorithm acts on the resulting projections, attention weights and text-conditioned readouts. Each experiment merges checkpoints of a single compatible backbone and seed. No parameters cross between LEAF, CBraMod and REVE-base.

## 1. Interfaces and conventions

$B$ is batch size, $C=65$ electrodes, $T$ samples per segment, $K$ candidate classes and $D$ feature width. Shapes omit batch only where specified. Matrices are stored **output × input**. For a row tensor, a linear layer implements $xW^\top+b$. In the tables, "LN" is layer normalization on the last axis. All class logits have shape $B\times K$. The [dataset table](../data/details/datasets.csv) gives actual sequence lengths and candidate order. The [montage](../data/details/montage.csv) gives all 65 slots and configured aliases. Do not alphabetize the slots or class names.

| Interface | Input | Operation | Output |
|---|---|---|---|
| Signal | One prepared trial | 200 Hz, common channel order, no additional whole-trial normalization by the experiment reader | $65\times800$ for 14 main datasets, $65\times2000$ for ADHD |
| Text | One task instruction, $K$ class strings | Look up the frozen MPNet bank, normalize each row | $p\in\mathbb R^{768}$ and $E\in\mathbb R^{K\times768}$ |
| Anchors | $p,E$ | Center candidate vectors, normalize, reintroduce label and instruction, normalize again | $H_d\in\mathbb R^{K\times768}$ |
| EEG encoder | $B\times65\times T$ | Frozen prefix, two adapted blocks per stream, branch-specific summary | See below |
| Semantic head | Encoded EEG and $H_d$ | Generate queries and readouts, sum branch scores | $Z\in\mathbb R^{B\times K}$ |
| Decision | $Z$, ordered candidate names | Select the maximum raw logit and map it to the candidate list | One class per trial |
| Merger | Folded source, $k$ independent specialist states, task text | Recompute the merged weights from the available set | One folded patch for the same frozen backbone |

The **raw acquisition and preprocessing** vary by dataset. These interfaces begin at the archived HDF5 inputs. The common montage describes array slots and does not establish that all original devices recorded all 65 electrodes. The experiment uses pretrained EEG weights and precomputed text embeddings. It does not train a text encoder or use a generative language model during merging.

### Shape trace for both durations

| Stage | 4 seconds | 10 seconds | Rule |
|---|---|---|---|
| LEAF windows per stream | 8 | 20 | $N=\lfloor T/100\rfloor$ |
| LEAF neural tokens | $16\times256$ | $40\times256$ | Concatenate two streams along time |
| LEAF packed spectral tokens | $54\times256$ | $54\times256$ | 6 bands × 9 words, storage layout only |
| LEAF input to head | $70\times256$ | $94\times256$ | Split off the last 54 words before attention |
| CBraMod output | $65\times4\times200$ | $65\times10\times200$ | $P=T/200$ |
| REVE-base output | $65\times4\times512$ | $65\times11\times512$ | $P=1+\lfloor(T-200)/180\rfloor$ |
| Electrode summaries | $65\times400$ or $65\times1024$ | Same | Mean and log variance over patches |
| Electrode attention / direct path | $K\times256$ / $2080$ | Same | One pooled vector per candidate and one spatial vector per trial |

## 2. Text and the common attentive score

Let $N(v)=v/\max(\|v\|_2,10^{-12})$. With the first instruction for the task family and unit label embeddings, use

$$a_c=N\left(N\left(e_c-\frac{1}{K}\sum_j e_j\right)+0.35e_c+0.35p\right),\qquad H_d=[a_c^\top]_{c=1}^{K}.$$

The [prompt inventory](../data/details/prompts.csv) flags the native wording. Every candidate is scored, including during evaluation. The true label is only used as a training target or in evaluation and visualization. For the neural attention path of each backbone, input features $X$ are projected into tokens $U$ of width 128. Query generation $Q=H_dW_q^\top+b_q$ gives $K\times128$, broadcast across trials. This external text-to-query map precedes the internal projections of multi-head attention.

For each of four heads of width $d=32$,

$$A_j=\operatorname{softmax}_{\rm tokens}\left((QW_{Q,j}^\top)(UW_{K,j}^\top)^\top/\sqrt d\right),\qquad L=\operatorname{Concat}_j(A_jUW_{V,j}^\top)W_O^\top.$$

Projection biases are omitted in the equation. Packed QKV weights are $384\times128$, and the output matrix is $128\times128$. Let $A=\frac14\sum_j A_j$. The second moment uses the **projected tokens before the internal value map**, with the attention probabilities averaged over heads.

$$V=\log\max\{A(U\odot U)-(AU)\odot(AU),10^{-6}\},\quad F=[\operatorname{LN}_{\rm learned}(L)\,;\,\operatorname{LN}(V)],\quad z^{\rm att}_{bc}=2F_{bc}^{\top}W_ra_c.$$

Here $A$ is $B\times K\times L_{\rm tok}$, $F$ is $B\times K\times256$, and $W_r$ is $256\times768$ without bias. The log-variance normalization is parameter-free. The attention head has zero attention dropout. Neither the internal packed query slice nor the 256-dimensional attentive readout is a direct spatial or band block.

## 3. LEAF

**Frozen prefix.** Divide the 65-channel signal into disjoint 100-sample windows. Reshape to $(BN,1,65,100)$. A temporal convolution $1\to64$ with kernel $1\times40$ and padding $(0,20)$ yields width 101. A $65\times1$ spatial convolution $64\to64$ reduces the electrode dimension to 1. SyncBatchNorm, GELU and max pooling $1\times10$ with stride 10 give $64\times1\times10$, flattened to 640. Tokenizer dropout is configured at 0.5 and is inactive in the frozen evaluation-mode prefix. Each stream has its own $640\to256$ input map. Add the shared positional embedding, maximum 20 windows.

**Two streams.** Each has 12 pre-normalized transformer blocks, 8 heads × 32, FFN $256\to1024\to256$ with GELU. One stream is bidirectional, the other causal. Blocks 0–9 produce the cached representations. Adapt blocks 10–11 in both streams, retaining the causal mask and separate final norms. Stack the outputs to $B\times2N\times256$. The neural path uses $256\to128$ tokens and the common score above. The task head here is the experiment's spectral head, separate from the upstream instruction-tuned Q-Former.

**Parallel spectral path.** Subtract the time mean per channel, apply the periodic Hann window and take an unnormalized real FFT. Select half-open bands [1,4), [4,8), [8,13), [13,20), [20,35), [35,80) Hz. For the $65\times n_b$ Fourier matrix $X_b$ in band $b$ compute

$$S_b=\operatorname{Re}(X_bX_b^*)/(Tn_b),\quad q_b=\max(\operatorname{diag}S_b,10^{-8}),\quad R_b=\operatorname{diag}(q_b)^{-1/2}S_b\operatorname{diag}(q_b)^{-1/2}.$$

Each band supplies 65 log powers and $65\times64/2=2080$ strict upper-triangle correlations. Concatenate to 2,145 features. Zero-pad to 2,304 for packing, then discard the 159 padding entries per band. Project $2145\to96$ and add a learned $6\times96$ band embedding initialized with standard deviation 0.05. Denote the result by $U_s$. The spectral query maps $768\to96$. Four heads × 24 use packed $288\times96$ QKV and $96\times96$ output weights. There is no spectral attention variance branch.

$$z_{bc}=z^{\rm att}_{bc}+\operatorname{LN}(L^s_{bc})^\top W_s a_c+\operatorname{vec}(\operatorname{LN}(U_{s,b}))^\top W_b a_c.$$

The two spectral readouts have shapes $96\times768$ and $576\times768$. The latter has six blocks of 96. Spectral LN operates on each 96-vector with no learned affine term. Only the first term has the factor of two.

## 4. CBraMod

Reshape EEG into $B\times65\times P\times200$ disjoint patches. The frozen patch embedding uses three convolutions with output width 25 channels, temporal kernels 49, 3, 3, strides 25, 1, 1 and symmetric padding 24, 1, 1. Each uses GroupNorm with 5 groups and GELU. Flatten $25\times8$ to 200. Add a projection of 101 forward-normalized real-FFT magnitudes to 200 with dropout 0.1 inactive under evaluation. The native depthwise positional convolution uses kernel $19\times7$, padding $9\times3$, 200 groups. Add the positional output to the patch embedding. This internal frequency pathway is distinct from the extra six-band LEAF readout.

Blocks 0–9 are frozen. In each of the two adapted criss-cross blocks, pre-normalize and split the 200 features into two groups of 100. Spatial attention sees $(BP,65,100)$, temporal attention sees $(65B,P,100)$. Each uses four heads of width 25. Concatenate back to 200, add the residual, apply a second pre-norm and a GELU FFN $200\to800\to200$ with residual. The downstream summary receives the full $B\times65\times P\times200$ tensor.

## 5. REVE-base

Unfold patches of length 200 with 20 samples of overlap, stride 180. The code uses complete patches only. The final 4-second patch ends at sample 740 exclusive. Ten-second inputs use all 2,000 samples. Map $200\to512$ and flatten to $65P$ tokens. Look up three-dimensional electrode positions in montage order, append the patch time coordinate, and add a normalized sum of the 4D Fourier features and learned position MLP. The loaded configuration uses four frequencies. The MLP is a bias-free $4\to512$ projection, GELU and LN.

The prefix runs 20 of 22 blocks. Blocks 20–21 use RMSNorm, 8 heads × 64, bias-free QKV and output maps, and a gated FFN. For normalized input $X$, split $[U,V]=XW_1^\top$ into two widths of **1,361**, then use $(U\odot\operatorname{GELU}(V))W_2^\top$. The exact first projection width is 2,722. Attention and FFN each have a residual. Reshape the output to $B\times65\times P\times512$. The adapted attention uses scaled dot-product attention without dropout.

### Electrode head shared by CBraMod and REVE-base

$$X=[\operatorname{mean}_P H\,;\,\log\max(\operatorname{var}_P H,10^{-6})],\qquad U=XW_u^\top+b_u+E_u,\quad V=XW_v^\top+b_v+E_v.$$

Use population variance. $X$ has 400 features per CBraMod electrode and 1,024 per REVE electrode. $U$ has width 128, $V$ width 32. The learned position tables $E_u$ and $E_v$ are $1\times65\times128$ and $1\times65\times32$, initialized with standard deviation 0.02. Use $U$ in the attentive score. The spatial score uses normalized electrode features in their original order.

$$z_{bc}=z^{\rm att}_{bc}+\operatorname{vec}(\operatorname{LN}(V_b))^\top W_{\rm spatial}a_c,\qquad W_{\rm spatial}\in\mathbb R^{2080\times768}.$$

## 6. Adapter placements and parameter audit

For each adapted matrix $W\in\mathbb R^{o\times i}$, $A\in\mathbb R^{r\times i}$ and $B_L\in\mathbb R^{o\times r}$. The update is $(\alpha/r)B_LA$. Cost is $r(i+o)$ trainable scalars. Initialize $A$ with Kaiming uniform using $a=\sqrt{5}$, $B_L=0$. Use $\alpha=r$. Only these factors and the full classifier train in the main tracks. Backbone biases, normalization parameters and the frozen prefix stay fixed. Folding writes the adapted weight, so the forward graph needs no extra adapter branch.

| Encoder | Adapted copies | Matrices per copy, output × input | Rank-16 scalars per copy |
|---|---:|---|---:|
| LEAF | 4 | QKV 768×256, O 256×256, FF1 1,024×256, FF2 256×1,024 | 65,536 |
| CBraMod | 2 | Spatial and temporal each use 300×100 and 100×100, then FF1 800×200 and FF2 200×800 | 51,200 |
| REVE-base | 2 | QKV 1,536×512, O 512×512, FF1 2,722×512, FF2 512×1,361 | 130,864 |

| Encoder | Full head | Rank-16 adapters | Trainable source or specialist | Trainable Joint10 | Folded patch elements |
|---|---:|---:|---:|---:|---:|
| LEAF | 1,228,000 | 262,144 | 1,490,144 | 1,752,288 | 4,373,728 |
| CBraMod | 2,033,344 | 102,400 | 2,135,744 | 2,238,144 | 2,833,344 |
| REVE-base | 2,133,184 | 261,728 | 2,394,912 | 2,656,640 | 8,411,328 |

The [counts](../data/details/parameters.csv) were checked against saved FP32 tensors and the byte ledger. A patch excludes the frozen prefix and includes the folded top matrices and complete head. The [tensor inventory](../data/details/tensor-inventory.csv) lists every key, including biases, embeddings, learnable normalization and the semantic-fit mask. The semantic fit touches 884,736 LEAF and 1,892,352 CBraMod or REVE parameters. Training does not estimate one separate head per class.

## 7. Interfaces at consolidation

| Path | Projection $W$ | Source evidence matrix | Protected rank | Maps consumed by T | Semantic output widths |
|---|---|---|---:|---|---|
| LEAF neural | 128×256 | 128×256, transposed K and V | 24 | K,V | 128 query, 256 readout |
| LEAF spectral | 96×2,145 | 96×119, seven blocks × 17 source anchors | 16 | K,V and six direct band blocks | 96 query, 96 attentive readout, 576 direct |
| Electrode tokens | 128×400 or 128×1,024 | 128×256, transposed K and V | 24 | K,V | 128 query, 256 readout |
| Electrode spatial | 32×400 or 32×1,024 | 32×1,105, 65 blocks × 17 source anchors | 12 | 65 direct spatial blocks | 2,080 direct |

The projection width $h$ gives a square $h\times h$ transport map for each source or expert. The text fit uses all two-dimensional head weights of input width 768, ignoring biases. The former and latter are different tests on different matrices. See [SEAM methodology](../SEAM_Methodology.md) for the actual operators, linear approximation, repeated anchors and zero-arrival branch. The [stage table](../data/details/anchor-steps.csv) records Gram sizes and conditioning.
