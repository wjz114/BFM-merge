"""Check all validation shards and report the prespecified comparisons."""
import csv
import json
from statistics import mean, stdev

from build import GAINS, HERE, RESULTS, TASKS, p

TRACKS = ('leaf', 'cb', 'reve')


def summarize(track):
    root = RESULTS / track if track == 'reve' else RESULTS / 'dual4' / track
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['split'] == 'val'
    for file in (HERE / 'operators.py', HERE / 'build.py', HERE / 'run_dev.py', HERE / 'PROTOCOL.md'):
        assert manifest['hashes'][file.name] == p.sha(file)
    data = [json.loads((root / f'{t}.json').read_text()) for t in TASKS]
    assert all(len(d['seeds']) == 3 and not d['mismatches'] for d in data)
    methods = list(data[0]['seeds'][0])
    assert len(methods) == 31
    for d in data:
        for seed in d['seeds']:
            assert list(seed) == methods
            for result in seed.values():
                cm = result['confusion']
                assert sum(map(sum, cm)) == d['trials']
                assert abs(mean(row[i] / sum(row) for i, row in enumerate(cm)) - result['bacc']) < 1e-6
    rows = {}
    for method in methods:
        scores = [[d['seeds'][s][method]['bacc'] * 100 for d in data] for s in range(3)]
        values = list(map(mean, scores))
        rows[method] = dict(track=track, method=method, ten=mean(values), sd=stdev(values),
                            source=mean(mean(v[:5]) for v in scores),
                            arrivals=mean(mean(v[5:]) for v in scores),
                            seed0=values[0], seed1=values[1], seed2=values[2], selected=False)
    for op in ('wudi', 'jnsp', 'ta'):
        for head in ('direct', 'krr', 'head'):
            group = [rows[f'{op}_{head}_{g:g}'] for g in GAINS]
            max(group, key=lambda row: row['ten'])['selected'] = True
    print(track, sum(d['trials'] for d in data), 'validation trials')
    for k, v in rows.items():
        if v['selected'] or '_' not in k or k in ('gast_mean', 'no_transport', 'mean_transport'):
            print(k, *(round(v[j], 3) for j in ('ten', 'source', 'arrivals')))
    for rule in ('mean', 'protected'):
        pairs = [pair for seed in range(3)
                 for block in json.loads((root / f'residuals_{seed}.json').read_text())[rule].values()
                 for pair in block.values()]
        print(rule, 'residual', [round(mean(x), 5) for x in zip(*pairs)])
    return list(rows.values())


if __name__ == '__main__':
    rows = [row for track in TRACKS for row in summarize(track)]
    with (RESULTS / 'summary.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
