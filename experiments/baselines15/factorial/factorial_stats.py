"""Estimate factorial contrasts from participant confusion counts."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[4] / 'paper'
sys.path.insert(0, str(HERE.parents[1] / 'subject_stats15'))
import analyze as stats

CELLS = [f'{i:03b}' for i in range(8)]
FACTORS = 'SPT'
TRACKS = dict(leaf='LEAF', cb='CBraMod', reve='REVE-base')
NAMES = ['Mean', 'T', 'P', 'P + T', 'S', 'S + T', 'S + P', 'S + P + T']


def contrasts():
    effects = {}
    for label in ('S', 'P', 'T', 'SP', 'ST', 'PT', 'SPT'):
        effects[label] = np.array([np.prod([1 if c[FACTORS.index(f)] == '1' else -1
                                            for f in label]) for c in CELLS]) / (2**(3-len(label)))
    for f in FACTORS:
        i = FACTORS.index(f)
        effects['full_minus_without_' + f] = np.eye(8)[7] - np.eye(8)[7 - 2**(2-i)]
    for s in (0, 1):
        effects[f'PT_given_S{s}'] = effects['PT'] + (s - .5)*effects['SPT']
    effects['full_minus_mean'] = np.eye(8)[7] - np.eye(8)[0]
    return effects


def write(name, rows):
    with (PAPER / 'data' / f'factorial-{name}.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compute(track, resample):
    from run import p, infer, CONTROLS
    root = HERE / 'results' / track
    seal = p.sha(root/'manifest.json')
    assert infer.TASKS == stats.TASKS
    assert json.loads((root/'manifest.json').read_text())['files']['run.py'] == p.sha(HERE/'run.py')
    ref = json.loads(((p.HERE if track=='reve' else p.DUAL)/'results/final'/f'{track}.json').read_text())
    values, matrices, per_task = {}, {}, []
    total = checked = 0
    for d in p.TASKS:
        record = json.loads((root / f'{d}.json').read_text())
        assert record['seal'] == seal and not record['mismatches']
        total += record['trials']
        for view in (['native', 'blind'] if d in p.BLIND else ['native']):
            for s, row in enumerate(record['seeds']):
                for c, key in CONTROLS.items():
                    assert row[c][view]['confusion'] == ref[d][s][key][view]['confusion']
                    checked += 1
            cm = np.array([[row[c][view]['confusion'] for row in record['seeds']] for c in CELLS])
            assert np.all(cm.sum(-1) == cm[0, 0].sum(-1))
            scores = 100 * (cm.diagonal(axis1=-2, axis2=-1) / cm.sum(-1)).mean(-1)
            values[d, view] = scores
            for c, v in zip(CELLS, scores):
                per_task.append(dict(backbone=track, dataset=d, view=view, cell='SPT_'+c,
                                     mean_pct=v.mean(), seed0=v[0], seed1=v[1], seed2=v[2]))
            if view=='native' and d in stats.TASKS:
                sub = np.array([[row[c]['subjects'] for row in record['seeds']] for c in CELLS])
                assert np.array_equal(sub.sum(2), cm)
                assert np.all(sub.sum(-1) == sub[0, 0].sum(-1))
                matrices[d] = sub.mean(1)
    assert total == 49194 and checked == 207
    cells, effects = [], []
    for metric, datasets in dict(ten=stats.TASKS, source=p.SOURCE, arrivals=p.EXPERT,
                                 ood=p.OOD, blind_lr=p.BLIND).items():
        v = np.mean([values[d, 'blind' if metric=='blind_lr' else 'native'] for d in datasets], axis=0)
        for code, label, a in zip(CELLS, NAMES, v):
            cells.append(dict(backbone=track, metric=metric, cell='SPT_'+code, modules=label,
                              mean_pct=a.mean(), sd_pct=a.std(ddof=1), seed0=a[0], seed1=a[1], seed2=a[2]))
        for label, weights in contrasts().items():
            paired = weights @ v
            low = high = ''
            if metric in ('ten', 'source', 'arrivals'):
                boot = np.zeros(stats.BOOT_DRAWS)
                for d in datasets:
                    counts = matrices[d]
                    numer = np.einsum('c,cij->ij', weights, counts.diagonal(axis1=2, axis2=3))
                    den = counts[0].sum(-1)
                    w = resample.boot[d]
                    boot += 100 * ((w @ numer)/(w @ den)).mean(1) / len(datasets)
                low, high = np.quantile(boot, [.025,.975])
            effects.append(dict(backbone=track, metric=metric, contrast=label, delta_pp=paired.mean(),
                                ci_low_pp=low, ci_high_pp=high, seed0=paired[0], seed1=paired[1], seed2=paired[2]))
    return cells, effects, per_task


if __name__ == '__main__':
    resample = stats.Resampling()
    results = [compute(t, resample) for t in TRACKS]
    for name, blocks in zip(('cells','effects','tasks'), zip(*results)):
        rows = sum(blocks, [])
        write(name, rows)
        for r in rows:
            if r.get('metric') == 'ten':
                print(r['backbone'],r.get('modules',r.get('contrast')),
                      *[round(r[k], 3) for k in ('mean_pct','delta_pp','ci_low_pp','ci_high_pp') if k in r])
