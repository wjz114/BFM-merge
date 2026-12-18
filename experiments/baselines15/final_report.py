"""Validate the additional test records and aggregate identical task groups."""
import csv
import json
from statistics import mean, stdev
from build import HERE, p

OUT = HERE / "final"

GROUPS = dict(ten=p.SOURCE + p.EXPERT, src=p.SOURCE, exp=p.EXPERT,
              ood=p.OOD, blind_lr=p.BLIND)
NAMES = dict(leaf='LEAF', cb='CBraMod', reve='REVE-base')


def read_scores(track):
    root = OUT / track
    digest = p.sha(root / 'manifest.json')
    for file in (HERE / 'operators.py', HERE / 'build.py', HERE / 'final_test.py', HERE / 'FINAL.md'):
        assert p.sha(file) == json.loads((root / 'manifest.json').read_text())['hashes'][file.name]
    original = p.HERE if track == 'reve' else p.DUAL
    ref = json.loads((original / f'results/final/{track}.json').read_text())
    scores = {}
    controls = trials = 0
    for d in p.TASKS:
        shard = json.loads((root / f'{d}.json').read_text())
        assert shard['seal'] == digest and len(shard['seeds']) == 3
        trials += shard['trials']
        for seed, row in enumerate(shard['seeds']):
            record = ref[d][seed]
            row['gast_mean'] = record['gast_mean/5']
            for view in (['native', 'blind'] if d in p.BLIND else ['native']):
                baseline = record['source'][view]['confusion']
                assert row['source'][view]['confusion'] == baseline, (track, d, seed, view)
                controls += 1
                for method, result in row.items():
                    cm = result[view]['confusion']
                    assert list(map(sum, cm)) == list(map(sum, baseline))
                    score = mean(r[i] / sum(r) for i, r in enumerate(cm))
                    assert abs(score - result[view]['bacc']) < 1e-6
                    scores[d, seed, view, method] = 100 * score
    assert trials == 49194 and controls == 69
    print(track, trials, controls)
    return scores


def main():
    rows = []
    tasks_out = []
    table = ['# WUDI and JNSP on the original final splits', '',
             'Balanced accuracy in percent, averaged over seeds 0–2. The ten-task column reports sample SD across seeds. Source and GAST-Mean use the original evaluation for comparison. The five OOD and eight blind datasets overlap.', '',
             '| Backbone | Method | Ten tasks | Sources | Arrivals | OOD | Blind LR |',
             '|---|---|---:|---:|---:|---:|---:|']
    for track, name in NAMES.items():
        scores = read_scores(track)
        for method in ('source', 'wudi', 'jnsp', 'gast_mean'):
            cells = [name, method]
            for view, datasets in [('native', p.TASKS), ('blind', p.BLIND)]:
                for d in datasets:
                    vals = [scores[d, seed, view, method] for seed in range(3)]
                    tasks_out.append([name, method, d, view, mean(vals), stdev(vals), *vals])
            for metric, tasks in GROUPS.items():
                view = 'blind' if metric == 'blind_lr' else 'native'
                values = [mean(scores[d, seed, view, method] for d in tasks) for seed in range(3)]
                mu, sd = mean(values), stdev(values)
                rows.append([name, method, metric, *[round(v, 6) for v in (mu, sd, *values)]])
                cells.append(f'{mu:.2f} ± {sd:.2f}' if metric == 'ten' else f'{mu:.2f}')
            table.append('| ' + ' | '.join(cells) + ' |')
    with (OUT / 'per_task.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('backbone method dataset view mean_pct sd_pct seed0_pct seed1_pct seed2_pct'.split())
        writer.writerows(tasks_out)
    with (OUT / 'comparison.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('backbone method metric mean_pct sd_pct seed0_pct seed1_pct seed2_pct'.split())
        writer.writerows(rows)
    table.extend(['', 'Both external methods use unit gain and the shared EEG classifier adaptation described in the [fixed protocol](../FINAL.md). No KRR substitution or gain search was used. The earlier development sweep is excluded. These cohorts have been evaluated before. Seed variation alone does not establish significance.',
                  '', 'All 207 source confusion matrices matched the archive. Each backbone used 49,194 native trials per seed. The 45 dataset records contain the per-seed class counts and scores. See [aggregates](comparison.csv).',
                  '', 'From the parent folder run `python -B final_test.py reve --gpu 1`, `python -B final_test.py leaf cb --gpu 0` and `python -B final_report.py`. Completed records are reused.'])
    (OUT / 'README.md').write_text('\n'.join(table) + '\n')


if __name__ == '__main__':
    main()
