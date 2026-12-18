"""Validation-only scoring. No training, final or OOD entry point."""
import argparse
import fcntl
import json
import os
import time

import torch

from build import HERE, RESULTS, TASKS, build, p


@torch.inference_mode()
def evaluate(model, groups, batch, prompt, device):
    scores = {}
    y = batch['y']
    for group in groups:
        first = next(iter(group.values()))
        model.restore({k: v for k, v in first.items() if k.startswith('top.')})
        features = torch.cat([model.representations(p.inputs(batch, slice(i, i + 96), device))
                              for i in range(0, len(y), 96)])
        for name, state in group.items():
            assert all(first[k] is v or torch.equal(first[k], v)
                       for k, v in state.items() if k.startswith('top.'))
            model.restore({k: v for k, v in state.items() if k.startswith('head.')})
            logits = torch.cat([model.head(chunk, prompt) for chunk in features.split(256)])
            if not logits.isfinite().all():
                raise ValueError(name)
            scores[name] = p.metrics(logits, y)
    return scores


def run(track, device):
    start = time.monotonic()
    inputs = [HERE / name for name in ('operators.py', 'build.py', 'run_dev.py', 'PROTOCOL.md')]
    inputs.extend([p.LOCK, p.DUAL / 'split_sha256.json'])
    manifest = dict(track=track, split='val', seeds=[0, 1, 2], torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(), hashes={f.name: p.sha(f) for f in inputs})
    root = RESULTS / track
    path = root / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Experiment changed. Use a separate results directory.')
    p.dump(path, manifest)
    previous = p.HERE if track == 'reve' else p.DUAL
    ref = json.loads((previous / 'results/dev' / f'{track}.json').read_text())
    print(track, 'building', flush=True)
    banks = []
    for seed in range(3):
        groups, diag = build(track, seed, device)
        banks.append(groups)
        p.dump(root / f'residuals_{seed}.json', diag)
        print(track, seed, 'built', round(time.monotonic() - start, 1), flush=True)
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track, base, 0).to(device).eval()
    ctx = p.contexts(TASKS, device)
    for name in TASKS:
        shard = root / f'{name}.json'
        if shard.exists():
            continue
        batch = p.read_strengthen_batch(base, track, name, 'val', device)
        batch = {k: v.to(device) for k, v in batch.items()}
        rows = [evaluate(model, groups, batch, ctx[name], device) for groups in banks]
        differences = {}
        for seed, row in enumerate(rows):
            for method in ('gast_mean', 'no_transport', 'naive'):
                expected = ref[name][seed][method + '/5']['native']['confusion']
                if row[method]['confusion'] != expected:
                    differences[f'{seed}/{method}'] = expected
        p.dump(shard, dict(seeds=rows, mismatches=differences, trials=len(batch['y'])))
        print(track, name, 'control differences', len(differences),
              'elapsed', round(time.monotonic() - start, 1), flush=True)
        del batch
    print(track, 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks', nargs='+', choices=['leaf', 'cb', 'reve'])
    parser.add_argument('--gpu', required=True, choices=['0', '1'])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = p.device_setup()
    RESULTS.mkdir(exist_ok=True)
    for track in args.tracks:
        with (RESULTS / f'{track}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(track, device)
