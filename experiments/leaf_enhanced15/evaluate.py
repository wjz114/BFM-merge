"""Score fixed enhanced models with the archived splits and batch sizes."""
import json
import time
import h5py
import torch
from experiment import (HERE, DUAL, ENH, OUT, EXPERT, SOURCE, TASKS, SingleModel, setup,
                        causal_mid, load, merge, dest, sha, dump, e)
from data import BLIND, LABELS, DATA, get_blocks, row_sha

RESULTS = HERE / 'results'


def build_states(mode, seed, ctx):
    base = load(mode, seed, 'source')
    experts = {d: load(mode, seed, d) for d in EXPERT}
    states = {'source': base, **experts}
    for k in range(1, 6):
        seen = {d: experts[d] for d in EXPERT[:k]}
        states[f'gast_mean/{k}'] = merge('leaf', base, seen, ctx, 'gast_mean')
    return states


def seal():
    files = [HERE/'experiment.py', HERE/'PROTOCOL.md', HERE/'evaluate.py', ENH/'model.py',
             DUAL/'split_sha256.json', DUAL/'results/final/leaf.json', DUAL/'integration.py',
             DUAL/'head.py', DUAL/'engine.py', DUAL/'leaf_top.py', DUAL/'spectrum.py',
             DUAL/'data.py', DUAL/'relations.py', e.CKPT]
    for seed in range(3):
        row = json.loads((OUT/'single'/f'seed{seed}'/'timing.json').read_text())
        assert row['code'] == sha(files[0]) and row['protocol'] == sha(files[1])
        assert row['enhanced'] == sha(files[3]) and row['original'] == sha(DUAL/'engine.py')
        files.extend(dest('single', seed, role) for role in ['source', *EXPERT])
    key = {str(p.relative_to(HERE.parents[3])): sha(p) for p in files}
    path = RESULTS / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == key
    else:
        dump(path, key)
    return sha(path)


@torch.no_grad()
def batch_for(prefix, name, device):
    expected = json.loads((DUAL/'split_sha256.json').read_text())[name]['final']
    xx, yy, ss = [], [], []
    with h5py.File(DATA/f'{name}.h5') as f:
        blocks = list(get_blocks(f, name, 'final'))
        assert row_sha(blocks) == expected
        for x, y, rows, _ in blocks:
            for i in range(0, len(rows), 64):
                idx = rows[i:i+64]
                sl = slice(idx[0], idx[-1]+1)
                eeg = torch.from_numpy(x[sl][idx-idx[0]]).to(device).float()
                xx.append(causal_mid(prefix, eeg).half())
                ss.append(e.spectral_features(eeg, 200).half())
                yy.append(torch.from_numpy(y[sl].reshape(-1)[idx-idx[0]].astype('int64')))
    assert sum(map(len, yy)) == sum(expected['groups'].values())
    return dict(x=torch.cat(xx), spec=torch.cat(ss), y=torch.cat(yy).to(device))


@torch.inference_mode()
def scores(model, states, name, batch, ctx, device):
    y = batch['y']
    result = {}
    for key in ['source', *[f'gast_mean/{k}' for k in range(1,6)], *([name] if name in EXPERT else [])]:
        model.restore(states[key])
        feats = torch.cat([model.representations(e.inputs(batch, slice(i,i+96), device))
                           for i in range(0, len(y), 96)])

        def classify(features, task, target):
            logits = torch.cat([model.head(z, ctx[task]) for z in features.split(256)])
            assert logits.isfinite().all()
            return e.metrics(logits, target)

        rec = {'native': classify(feats, name, y)}
        if name in BLIND:
            left, right = [LABELS[name].index(c) for c in ('Left', 'Right')]
            keep = (y == left) | (y == right)
            rec['blind'] = classify(feats[keep], 'MI_Cho2017', (y[keep] == right).long())
        result[key] = rec
    return result


def run():
    device = e.device_setup()
    torch.backends.cudnn.allow_tf32 = False
    RESULTS.mkdir(exist_ok=True)
    digest = seal()
    base, prefix = setup('single', device)
    model = SingleModel('leaf', base, 0).to(device).eval()
    context = e.contexts(TASKS, device)
    banks = [build_states('single', s, e.contexts(TASKS, 'cpu')) for s in range(3)]
    for states in banks:
        for state in states.values():
            assert set(state) == set(model.snapshot())
            assert all(t.isfinite().all() for t in state.values())
    start = time.perf_counter()
    for name in TASKS:
        path = RESULTS / f'{name}.json'
        if path.exists():
            assert json.loads(path.read_text())['digest'] == digest
            continue
        batch = batch_for(prefix, name, device)
        rows = [scores(model, bank, name, batch, context, device) for bank in banks]
        dump(path, dict(digest=digest, trials=len(batch['y']), seeds=rows))
        print(name, len(batch['y']), round(time.perf_counter()-start, 1))
        del batch


if __name__ == '__main__':
    run()
