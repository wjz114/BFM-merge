# Figure 3 supplement

Use the final split, seeds 0–2 and the exact direct operators from FINAL.md. Rebuild each prefix from source and the first k experts in the original order. No gain selection, semantic head substitution or interpolation. Evaluate the ten native tasks for k=1 through 4. Reuse source and both endpoint scores from final/. Verify source predictions in every shard. Save auxiliary results in stages/ and keep original archives unchanged.

Run `python -B stages.py leaf cb --gpu 0` and `python -B stages.py reve --gpu 1`, then `python -B figure3.py`.
