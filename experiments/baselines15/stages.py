"""Supplemental native test evaluations for Figure 3. Reuse k=0 and k=5."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import torch

from final_test import HERE, METHODS, OUT, evaluate, infer, load, p, read_final, tensor_digest, updates

STAGES = HERE / 'stages'


def make_states(track, seed, device):
    source, available = load(track, seed)
    states = {'source': source}
    for k in range(1, 5):
        # Match endpoint reduction order only after selecting the canonical prefix.
        prefix = [available[d] for d in sorted(p.EXPERT[:k])]
        op = updates(source, prefix, device)
        for method in METHODS:
            state = {key: w + op[method][key] if key in op[method] else w
                     for key, w in source.items()}
            assert all(w.isfinite().all() for w in state.values())
            states[f'{method}/{k}'] = state
        print(track, seed, k, 'built', flush=True)
    return states


def run(track, device):
    root = STAGES / track
    infer.verify_manifest()
    endpoint = OUT / track / 'manifest.json'
    prev = json.loads(endpoint.read_text())
    assert prev['torch'] == str(torch.__version__)
    for file in ('operators.py', 'build.py', 'final_test.py'):
        assert p.sha(HERE / file) == prev['hashes'][file]
    torch.set_num_threads(2 if track == 'reve' else 4)
    banks = [make_states(track, seed, device) for seed in range(3)]
    torch.set_num_threads(2)
    weights = [{m: {key: tensor_digest(w) for key, w in state.items()}
                for m, state in bank.items()} for bank in banks]
    for s, row in enumerate(weights):
        assert row['source'] == prev['weights'][s]['source']
    manifest = dict(track=track, script=p.sha(Path(__file__)), endpoint=p.sha(endpoint),
                    order=p.EXPERT, weights=weights, tasks=infer.TASKS)
    seal = root / 'manifest.json'
    if seal.exists():
        assert json.loads(seal.read_text()) == manifest
    else:
        p.dump(seal, manifest)
    digest = p.sha(seal)
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track, base, 0).to(device).eval()
    ctx = p.contexts(infer.TASKS, device)
    for name in infer.TASKS:
        path = root / f'{name}.json'
        if path.exists():
            assert json.loads(path.read_text())['seal'] == digest
            continue
        original = json.loads((OUT / track / path.name).read_text())
        assert original['seal'] == manifest['endpoint']
        batch = read_final(base, track, name, device)
        batch = {key: v.to(device) for key, v in batch.items()}
        assert len(batch['y']) == original['trials']
        rows = [{m: evaluate(model, state, batch, name, ctx, device)['native']
                 for m, state in bank.items()} for bank in banks]
        for seed, row in enumerate(rows):
            assert row['source']['confusion'] == original['seeds'][seed]['source']['native']['confusion']
        p.dump(path, dict(seal=digest, seeds=rows, trials=len(batch['y'])))
        print(track, name, 'verified', flush=True)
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
