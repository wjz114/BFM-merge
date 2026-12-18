"""Build and fingerprint the five-expert, checkpoint-only development variants."""
import json
import os
from pathlib import Path
import sys

import torch

from operators import updates

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'icml_strengthen15'
sys.path.insert(0, str(PREV))
import pipeline as p
import integration as iso
from head import anchors

TASKS = p.SOURCE + p.EXPERT
GAINS = (1., .5, .2)
RESULTS = HERE / 'results'


def load(track, seed):
    files = json.loads(p.LOCK.read_text())['files']
    states = {}
    for role in ['source', *sorted(p.EXPERT)]:
        path = p.role_dest(track, seed, role)
        if p.sha(path) != files[os.path.relpath(path, PREV)]:
            raise ValueError(path)
        states[role] = torch.load(path, weights_only=True, map_location='cpu')
    return states.pop('source'), states


def align(track, base, experts, ctx, unaligned):
    """Apply the locked transport to either underlying bottleneck rule."""
    states = {**dict.fromkeys(p.SOURCE, base), **experts}
    tasks = list(states)
    source_anchors = torch.cat([anchors(ctx[d]) for d in p.SOURCE])
    phys, gram = iso.relation(tasks, ctx, 'language')
    merged = unaligned.copy()
    diagnostic = {}
    for key, _, _, att, direct, blocks in iso.geometries(track, base, source_anchors):
        w = merged[key]
        h = len(w)
        ops = {d: iso.transport(w, st[key]) for d, st in states.items()}
        a = w / w.norm()
        diagnostic[key] = {}
        for d in ['source', *experts]:
            name = p.SOURCE[0] if d == 'source' else d
            orig = states[name][key]
            b = orig / orig.norm()
            diagnostic[key][d] = [float((a - b).norm()), float((ops[name].T @ a - b).norm())]
        if att:
            def aligned(d):
                packed = states[d][att]
                return torch.cat([packed[:h], packed[h:] @ ops[d].T])
            ref = aligned(p.SOURCE[0])
            merged[att] = ref + sum(aligned(d) - ref for d in experts) / (len(experts) + 1)
        if direct:
            targets = []
            for d in tasks:
                anchor = anchors(ctx[d]).T
                y = states[d][direct] @ anchor
                linear = y[:blocks*h].reshape(blocks, h, -1)
                y = torch.cat([(ops[d] @ linear).reshape(blocks*h, -1), y[blocks*h:]])
                targets.append((y - base[direct] @ anchor).T)
            coeff = torch.linalg.solve(gram + .1 * torch.eye(len(gram)), torch.cat(targets))
            merged[direct] = base[direct] + coeff.T @ phys
    return merged, diagnostic


def build(track, seed, device):
    base, experts = load(track, seed)
    ctx = p.contexts(TASKS, 'cpu')
    family = 'leaf' if track == 'leaf' else 'cb'
    controls = {m: iso.merge(family, base, experts, ctx, m)
                for m in ('naive', 'no_transport', 'gast_mean')}
    naive = controls['naive']
    controls['mean_transport'], mean_diag = align(family, base, experts, ctx, naive)
    check, protected_diag = align(family, base, experts, ctx, controls['no_transport'])
    for key in base:
        torch.testing.assert_close(check[key], controls['gast_mean'][key], rtol=0, atol=0)
    groups = [controls]
    for method, delta in updates(base, list(experts.values()), device).items():
        for gain in GAINS:
            direct = {k: w + gain * delta[k] if k in delta else w for k, w in base.items()}
            semantic = direct.copy()
            full_head = direct.copy()
            for k, w in naive.items():
                if k.startswith('head.'):
                    full_head[k] = w
                    if w.ndim == 2 and w.shape[1] == 768:
                        semantic[k] = w
            groups.append({f'{method}_{variant}_{gain:g}': state for variant, state in
                           [('direct', direct), ('krr', semantic), ('head', full_head)]})
    for group in groups:
        for state in group.values():
            if set(state) != set(base) or not all(w.isfinite().all() for w in state.values()):
                raise ValueError((track, seed))
    return groups, dict(mean=mean_diag, protected=protected_diag)
