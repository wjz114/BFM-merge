"""Verify paired evaluation support and export the aggregate and per-task results."""
import csv
import json
from pathlib import Path
import statistics as stats

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / 'gast_dual15'
R = HERE/'results'


def read(path):
    return json.loads(path.read_text())


def bacc(cell):
    cm = cell['confusion']
    support = [sum(row) for row in cm]
    value = stats.mean(row[i]/support[i] for i,row in enumerate(cm))
    assert abs(value - cell['bacc']) < 1.e-6
    return value * 100., support


def summarize():
    tasks = list(read(DUAL/'split_sha256.json'))[:15]
    assert tasks[5] == 'MI_BCIC_IV2a' and tasks[9] == 'ADHD_AliMotie'
    old = read(DUAL/'results/final/leaf.json')
    new = {d:read(R/f'{d}.json') for d in tasks}
    assert sum(r['trials'] for r in new.values()) == 49194
    assert len({r['digest'] for r in new.values()}) == 1
    scores = {}
    with (R/'task_scores.csv').open('w', newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','seed','variant','view','dual_pct','single_pct','change_pp'])
        for d in tasks:
            for seed in range(3):
                for label, row in new[d]['seeds'][seed].items():
                    for view, record in row.items():
                        a, sa = bacc(old[d][seed][label][view])
                        b, sb = bacc(record)
                        assert sa == sb and (view != 'native' or sum(sb)==new[d]['trials'])
                        scores[d,seed,label,view] = (a,b)
                        w.writerow([d,seed,label,view,a,b,b-a])

    def group(ds, label, view='native'):
        return [[stats.mean(scores[d,s,d if label=='expert' else label,view][m]
                            for d in ds) for s in range(3)] for m in [0,1]]

    last = 'gast_mean/5'
    results = {}
    for tag, ds in [('ten',tasks[:10]),('source',tasks[:5]),('arrivals',tasks[5:10]),
                    ('ood',tasks[10:]),('blind',tasks[:2]+[tasks[5]]+tasks[10:])]:
        for key in ['source',last]:
            results[f'{tag}_{key}'] = group(ds,key,'blind' if tag=='blind' else 'native')
    results['specialists'] = group(tasks[5:10],'expert')
    results['merge_minus_specialists'] = [[v-r for v,r in zip(m,sp)] for m,sp in zip(
        results['arrivals_'+last],results['specialists'])]
    stages = [group(tasks[:10], 'source' if not k else f'gast_mean/{k}') for k in range(6)]
    for k,step in enumerate(stages):
        results[f'ten_k{k}'] = step
    results['ten_auc'] = [[sum(s[m][i]*w for s,w in zip(stages,[.1,.2,.2,.2,.2,.1]))
                           for i in range(3)] for m in range(2)]
    for d in tasks:
        results[d] = group([d],last)
    metrics = {}
    for key,(old_scores,new_scores) in results.items():
        diffs = [b-a for a,b in zip(old_scores,new_scores)]
        metrics[key] = {name:dict(seeds=vals,mean=stats.mean(vals),sd=stats.stdev(vals))
                        for name,vals in [('dual',old_scores),('single',new_scores),('change_pp',diffs)]}
        print(f'{key:30}', ' '.join(f'{v["mean"]:.3f} ± {v["sd"]:.3f}' for v in metrics[key].values()),
              'paired', [round(d,3) for d in diffs])
    summary = dict(metrics=metrics, training={})
    for mode,seed in [('dual',0),('single',0),('single',1),('single',2)]:
        folder = HERE/'outputs'/mode/f'seed{seed}'
        record = read(folder/'timing.json')
        if mode=='dual':
            for role in record['seconds']:
                prior = read(DUAL/'outputs/fit/leaf/seed0'/f'{role}.json')
                assert prior['sha256']==read(folder/f'{role}.json')['sha256'], role
        record['fit_seconds'] = sum(record['seconds'].values())
        summary['training'][f'{mode}_{seed}'] = record
    (R/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    summarize()
