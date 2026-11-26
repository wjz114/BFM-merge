"""Pin the developmental decision, code and manifest before any final data are read."""
import json
from data import HERE, CKPT, DIGEST, OUT, OLD, EXPERT, SOURCE, OOD, DATA
from prepare import sha, dump


def manifest():
    files=[*sorted(HERE.glob('*.py')),HERE/'PROTOCOL.md',HERE/'development_decision.json',HERE/'shared_inputs.json',
           HERE.parent/'semantic16/gate1.py',HERE.parents[1]/'load_datasets.py',HERE.parents[1]/'LEAF.py']
    files += [OUT/k/'MI_HighGamma_val.pt' for k in ('tokens','spectrum')]
    decision=json.loads((HERE/'development_decision.json').read_text())
    files.extend(OUT/'seed0'/decision['arch']/r/'best.pt' for r in ['source',*EXPERT,'joint10'])
    files.extend(HERE.parents[1]/name for name in ('load_config.py','configs/tasks.yaml','configs/LEAF_mpnet.yaml','configs/env.yaml','text_embeddings/mpnet-base.txt','text_embeddings/mpnet-base.npy'))
    import os
    return {os.path.relpath(p,HERE):sha(p) for p in files}


def verify():
    h=HERE/'locked_files.json'
    assert sha(h) in (HERE/'LOCK.md').read_text() and sha(CKPT)==DIGEST
    for f,digest in json.loads(h.read_text()).items():
        assert sha(HERE/f)==digest,f
    for f,digest in json.loads((HERE/'shared_inputs.json').read_text()).items():
        if f.startswith('outputs/'):
            assert sha(OLD/f)==digest,f
        else:
            seed,d=f.split('/')
            assert sha(OUT/seed/'base'/d/'best.pt')==digest
    old=json.loads((OLD/'data_files.json').read_text())
    for d in SOURCE+EXPERT+OOD:
        stat=(DATA/f'{d}.h5').stat()
        assert (stat.st_size,stat.st_mtime_ns)==(old[d]['bytes'],old[d]['mtime_ns'])
    return json.loads((HERE/'development_decision.json').read_text())


if __name__=='__main__':
    lock=HERE/'LOCK.md'
    if lock.exists():
        raise FileExistsError(lock)
    dec=json.loads((HERE/'development_decision.json').read_text())
    assert all(dec['gates'])
    dump(HERE/'locked_files.json',manifest())
    lock.write_text(f"""# Main experiment lock

All three seed-0 gates passed. Selected architecture `{dec['arch']}`, non-text integration `{dec['nontext']}`. The selection rule, update schedule, split order, three seeds, six comparators and two arrival orders are fixed in PROTOCOL.md and the versioned code. Ridge 0.1, MPNet cached embeddings and all official readouts remain fixed. Equal dataset weighting throughout. Undefined recovery denominators are omitted and counted. Report actual patch bytes alongside matched rollback-bank accounting.

SHA-256 of locked_files.json is {sha(HERE/'locked_files.json')}. The case is independent of this lock and is fixed separately before its own evaluation.

Run `python -B confirm.py SEED GPU` separately for seeds 0, 1, 2. Then run `python -B official.py 0` once. Each seed verifies shared source/expert and feature hashes, trains any missing selected model, and releases the 10-task Joint and both orders. Seed 0 uses its completed matched-budget development fit.
""")
