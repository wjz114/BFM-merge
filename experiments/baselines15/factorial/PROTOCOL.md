# Three-factor ablation · 2026-12-15

Supplement to 9ce5278. Fixed five-expert endpoint on LEAF, CBraMod and REVE-base, seeds 0–2. All eight cells share training, inference prompts, class anchors, source, same five specialists and arithmetic mean of folded top weights. No tuning or selection. Bit order S, P, T.

- S replaces averaging of text-conditioned weights with the locked semantic ridge solve. Switching S off keeps the language-conditioned classifier.
- P replaces the ordinary bottleneck mean with the original source-protected update (including complementary TSV and original scaling). This identifies the combined update rule.
- T maps attention K/V and direct linear readout blocks to merged coordinates before combination. With S off, average the transported matrices themselves over the source and five specialists. With S on, apply the maps before fitting anchor responses. Identity maps give the ordinary rule. Variance blocks stay in original coordinates.

Primary metric is ten-task macro BAcc in percentage points, computed within seed. Report the source, arrival, OOD and blind LR groups as secondary. For each factor average on-minus-off over four settings. Pair interactions are differences of differences averaged over the remaining switch. Triple interaction is the change in the P×T interaction with S. Also report removing one module from full GAST. Calculate marginal 95% participant bootstrap intervals using the existing subject supplement, average seeds before resampling. Interpret descriptively on historically evaluated cohorts. Recheck 100, 110, 111 against the archived native and blind confusion matrices.
