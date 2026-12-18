"""Independent scoring receipts for two fixed direct baseline extensions."""
import argparse
import fcntl
import json
import os
import sys

import torch

from build import HERE, load, p
from operators import updates
from banks import tensor_digest

sys.path.insert(0, str(HERE.parent / 'subject_stats15'))
import infer

OUT = HERE / 'final'
METHODS = ('wudi', 'jnsp')


def build_states(track, seed, device):
    source, experts = load(track, seed)
    op = updates(source, list(experts.values()), device)
    states = {'source': source}
    for method in METHODS:
        states[method] = {k: w + op[method][k] if k in op[method] else w
                          for k, w in source.items()}
        assert all(w.isfinite().all() for w in states[method].values())
    return states


@torch.no_grad()
def read_final(base, track, name, device):
    if name in infer.TASKS:
        return infer.read_batch(base, track, name, device)
    assert name in p.OOD
    if track == 'reve':
        return p.read_reve_batch(base, name, 'final', device)
    chunks = {}
    with p.h5py.File(p.DATA / f'{name}.h5', 'r') as f:
        blocks = list(p.get_blocks(f, name, 'final'))
        assert p.row_sha(blocks) == infer.SPLITS[name]['final']
        for x, y, rows, _ in blocks:
            for i in range(0, len(rows), 64):
                idx = rows[i:i+64]
                sl = slice(idx[0], idx[-1]+1)
                eeg = torch.from_numpy(x[sl][idx-idx[0]]).to(device).float()
                batch = {'y': torch.from_numpy(y[sl].reshape(-1)[idx-idx[0]].astype('int64'))}
                if track == 'cb':
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        batch['x'] = p.cb_mid(base, eeg)
                else:
                    batch['x'] = p.forward_mid10(base, eeg)
                    batch['spec'] = p.spectral_features(eeg, 200)
                for k, v in batch.items():
                    chunks.setdefault(k, []).append(v if k == 'y' else v.half().cpu())
    return {k: torch.cat(v) for k, v in chunks.items()}


@torch.inference_mode()
def evaluate(model, state, batch, name, ctx, device):
    model.restore(state)
    y = batch['y']
    features = torch.cat([model.representations(p.inputs(batch, slice(i, i+96), device))
                          for i in range(0, len(y), 96)])

    def classify(x, prompt, target):
        logits = torch.cat([model.head(c, ctx[prompt]) for c in x.split(256)])
        assert logits.isfinite().all()
        return p.metrics(logits, target)

    result = {'native': classify(features, name, y)}
    if name in p.BLIND:
        left, right = [p.LABELS[name].index(c) for c in ('Left', 'Right')]
        keep = (y == left) | (y == right)
        result['blind'] = classify(features[keep], 'MI_Cho2017', (y[keep] == right).long())
    return result


def run(track, device):
    root = OUT / track
    infer.verify_manifest()
    torch.set_num_threads(2 if track == 'reve' else 4)
    banks = [build_states(track, seed, device) for seed in range(3)]
    torch.set_num_threads(2)
    files = [HERE / f for f in ('build.py', 'operators.py', 'final_test.py', 'FINAL.md')]
    files.extend([p.LOCK, p.DUAL / 'release.json', infer.HERE / 'infer.py', infer.HERE / 'subject_map.json'])
    manifest = dict(track=track, torch=str(torch.__version__), hashes={f.name: p.sha(f) for f in files},
                    weights=[{m: {k: tensor_digest(w) for k, w in st.items()}
                              for m, st in bank.items()} for bank in banks])
    seal = root / 'manifest.json'
    if seal.exists():
        assert json.loads(seal.read_text()) == manifest
    else:
        p.dump(seal, manifest)
    digest = p.sha(seal)
    print(track, 'sealed', digest, flush=True)
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track, base, 0).to(device).eval()
    ctx = p.contexts(p.TASKS, device)
    for name in p.TASKS:
        path = root / f'{name}.json'
        if path.exists():
            assert json.loads(path.read_text())['seal'] == digest
            continue
        batch = read_final(base, track, name, device)
        batch = {k: v.to(device) for k, v in batch.items()}
        assert len(batch['y']) == sum(infer.SPLITS[name]['final']['groups'].values())
        scores = [{m: evaluate(model, state, batch, name, ctx, device)
                   for m, state in bank.items()} for bank in banks]
        p.dump(path, dict(seal=digest, seeds=scores, trials=len(batch['y'])))
        print(track, name, len(batch['y']), flush=True)
        del batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks', nargs='+', choices=['leaf', 'cb', 'reve'])
    parser.add_argument('--gpu', choices=['0', '1'], required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = p.device_setup()
    for track in args.tracks:
        with (HERE / f'results/{track}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(track, device)
