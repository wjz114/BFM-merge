"""Sealed endpoint-only S x P x T experiment."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build import align, anchors, iso, load, p
from final_test import infer, read_final, tensor_digest

CONTROLS = {'100': 'naive/5', '110': 'no_transport/5', '111': 'gast_mean/5'}


def map_blocks(weight, transform, blocks):
    h = transform.shape[0]
    rows = blocks * h
    mapped = transform @ weight[:rows].reshape(blocks, h, -1)
    return torch.cat([mapped.flatten(0, 1), weight[rows:]])


def average(weights):
    return weights[0] + sum(w - weights[0] for w in weights[1:]) / len(weights)


def make_cells(track, seed):
    base, experts = load(track, seed)
    ctx = p.contexts(infer.TASKS, 'cpu')
    family = 'leaf' if track == 'leaf' else 'cb'
    states = [base, *[experts[d] for d in sorted(experts)]]
    source_anchors = torch.cat([anchors(ctx[t]) for t in p.SOURCE])
    cells = {}
    for bit, method in [('0', 'naive'), ('1', 'no_transport')]:
        off = iso.merge(family, base, experts, ctx, method)
        on, _ = align(family, base, experts, ctx, off)
        if bit == '1':
            locked = iso.merge(family, base, experts, ctx, 'gast_mean')
            assert all(torch.equal(on[k], locked[k]) for k in base)
        for transport, state in [('0', off), ('1', on)]:
            cells['1' + bit + transport] = state
            plain = state.copy()
            for k, w in base.items():
                if k.startswith('head.') and w.ndim == 2 and w.shape[1] == 768:
                    plain[k] = average([s[k] for s in states])
            if transport == '1':
                for key, _, _, _, direct, blocks in iso.geometries(family, base, source_anchors):
                    if direct:
                        plain[direct] = average([map_blocks(s[direct], iso.transport(state[key], s[key]), blocks)
                                                 for s in states])
            cells['0' + bit + transport] = plain
    for k in base:
        assert torch.equal(cells['000'][k], average([s[k] for s in states]))
        if k.startswith('top.'):
            assert all(torch.equal(st[k], cells['000'][k]) for st in cells.values())
    return cells


@torch.inference_mode()
def score(model, cells, batch, name, ctx, device):
    model.restore(cells['000'])
    y = batch['y']
    feats = torch.cat([model.representations(p.inputs(batch, slice(i, i+96), device))
                       for i in range(0, len(y), 96)])
    subjects = None
    if name in infer.TASKS:
        subjects = torch.full_like(y, -1)
        for i, sub in enumerate(infer.MAPPING[name]['subjects']):
            subjects[sub['start']:sub['stop']] = i
        assert (subjects >= 0).all()

    def classify(x, prompt):
        logits = torch.cat([model.head(chunk, ctx[prompt]) for chunk in x.split(256)])
        assert logits.isfinite().all()
        return logits

    result = {}
    for code, state in cells.items():
        model.restore({k: v for k, v in state.items() if k.startswith('head.')})
        logits = classify(feats, name)
        r = {'native': p.metrics(logits, y)}
        if subjects is not None:
            r['subjects'] = infer.subject_confusions(logits, y, subjects).tolist()
        if name in p.BLIND:
            l, right = [p.LABELS[name].index(c) for c in ('Left', 'Right')]
            keep = (y == l) | (y == right)
            r['blind'] = p.metrics(classify(feats[keep], 'MI_Cho2017'), (y[keep] == right).long())
        result[code] = r
    return result


def run(track, device):
    root = HERE / 'results' / track
    infer.verify_manifest()
    torch.set_num_threads(2 if track == 'reve' else 4)
    banks = [make_cells(track, s) for s in range(3)]
    torch.set_num_threads(2)
    files = [Path(__file__), HERE/'PROTOCOL.md', HERE.parent/'build.py', HERE.parent/'final_test.py',
             infer.HERE/'infer.py', infer.HERE/'subject_map.json', p.LOCK, p.DUAL/'release.json']
    manifest = dict(track=track, torch=str(torch.__version__), files={f.name: p.sha(f) for f in files},
                    banks=[{c: {k: tensor_digest(v) for k, v in state.items()}
                            for c, state in bank.items()} for bank in banks])
    seal = root/'manifest.json'
    if seal.exists():
        assert json.loads(seal.read_text()) == manifest
    else:
        p.dump(seal, manifest)
    digest = p.sha(seal)
    print(track, 'sealed', digest, flush=True)
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track, base, 0).to(device).eval()
    ctx = p.contexts(p.TASKS, device)
    ref = json.loads(((p.HERE if track == 'reve' else p.DUAL)/'results/final'/f'{track}.json').read_text())
    for name in p.TASKS:
        path = root / f'{name}.json'
        if path.exists():
            assert json.loads(path.read_text())['seal'] == digest
            continue
        batch = read_final(base, track, name, device)
        batch = {k: v.to(device) for k, v in batch.items()}
        rows = [score(model, b, batch, name, ctx, device) for b in banks]
        mismatches = [(s, c, view) for s, row in enumerate(rows) for c, m in CONTROLS.items()
                      for view in ref[name][s][m]
                      if row[c][view]['confusion'] != ref[name][s][m][view]['confusion']]
        p.dump(path, dict(seal=digest, trials=len(batch['y']), seeds=rows, mismatches=mismatches))
        print(track, name, 'differences', mismatches, flush=True)
        del batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks', nargs='+', choices=['leaf', 'cb', 'reve'])
    parser.add_argument('--gpu', choices=['0','1'], required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = p.device_setup()
    for track in args.tracks:
        with (HERE.parent / f'results/{track}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(track, device)
