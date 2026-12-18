# Main experiment lock

All three seed-0 gates passed. Selected architecture `base`, non-text integration `mean`. The selection rule, update schedule, split order, three seeds, six comparators and two arrival orders are fixed in PROTOCOL.md and the versioned code. Ridge 0.1, MPNet cached embeddings and all official readouts remain fixed. Equal dataset weighting throughout. Undefined recovery denominators are omitted and counted. Report actual patch bytes alongside matched rollback-bank accounting.

SHA-256 of locked_files.json is e79567f71ca2db6e31952cca3cf13d9404a8fe466115925279fdb3033448fbfb. The case is independent of this lock and is fixed separately before its own evaluation.

Run `python -B confirm.py SEED GPU` separately for seeds 0, 1, 2. Then run `python -B official.py 0` once. Each seed verifies shared source/expert and feature hashes, trains any missing selected model, and releases the 10-task Joint and both orders. Seed 0 uses its completed matched-budget development fit.
