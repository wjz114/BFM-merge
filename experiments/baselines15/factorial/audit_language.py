"""Check diagnostics against raw high dimensional responses and EEG confusion counts."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from plot_maps import TRACKS, HERE, PAPER, OUT, digest


def validate():
    with (OUT/'language.csv').open() as f:
        rows = list(csv.DictReader(f))
    keys = ['011','111','shuffled']
    by_key = defaultdict(list)
    for r in rows:
        by_key[r['track'],int(r['seed']),r['dataset'],int(r['prompt_id']),r['method']].append(r)
    assert len(by_key)==945 and len(rows)==2970
    for t in TRACKS:
        for s in range(3):
            with np.load(OUT/f'{t}_{s}_language.npz') as bank:
                for (track, seed, d, i, method), group in by_key.items():
                    if (track,seed)!=(t,s):
                        continue
                    z, y = [bank[f'{d}_{i}_{m}'] for m in (method,'target')]
                    ratio = np.sqrt(np.sum((z-y)**2,1)/np.sum(y**2,1))
                    np.testing.assert_allclose(ratio, [float(r['relative_error']) for r in group])
                    assert len(set(r['label'] for r in group)) == len(y)
    for original in (True,False):
        pairs = []
        task_means = defaultdict(list)
        for (t,s,d,i,m),group in by_key.items():
            if (i==0)!=original or m!='011':
                continue
            vals = np.array([[float(r['relative_error']) for r in by_key[t,s,d,i,k]] for k in keys])
            pairs.extend(vals.T)
            task_means[d].append(vals.mean(1))
        x=np.array(pairs)
        print('canonical' if original else 'alternate',len(x),x.mean(0),'wins',
              (x[:,1]<x[:,0]).sum(),(x[:,1]<x[:,2]).sum())
        print('equal tasks',np.mean([np.mean(v,0) for v in task_means.values()],0))
    return by_key


def check_eeg(lookup):
    summaries = []
    for t, model in TRACKS.items():
        info = json.loads((OUT/f'{t}_wordings.json').read_text())
        assert info['script']==digest(HERE/'test_wordings.py')
        assert info['factorial']==digest(HERE/'results'/t/'manifest.json')
        assert len(info['results'])==315
        for row in info['results']:
            s,d,i,m = (row[k] for k in ['seed','dataset','prompt_id','method'])
            group = lookup[t,s,d,i,m]
            assert group[0]['instruction']==row['instruction'] and row['track']==t
            cm=np.array(row['confusion'])
            assert cm.shape==(len(group),len(group))
            score=100*np.mean(np.diag(cm)/cm.sum(1))
            np.testing.assert_allclose(score,row['bacc_pct'],atol=.00002)
            err=np.mean([float(r['relative_error']) for r in group])
            summaries.append([model,s,d,i,row['instruction'],m,len(group),err,int(cm.sum()),score])
    assert len(set(tuple(r[:6]) for r in summaries))==945
    for name in [*TRACKS.values(),'all']:
        for orig in [True,False]:
            groups=defaultdict(list)
            for model,s,d,i,_,m,_,err,_,score in summaries:
                if name in [model,'all'] and (i==0)==orig:
                    groups[m,d].append((err,score))
            print(name, 'original' if orig else 'alternate',*[np.mean([np.mean(a,0) for (k,d),a in groups.items() if k==m],0).round(4) for m in ('011','111','shuffled')])
    with (PAPER/'data/semantic-alignment.csv').open('w', newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['backbone','seed','dataset','prompt_id','instruction','method','classes',
                    'mean_relative_response_error','n_trials','bacc_pct'])
        w.writerows(summaries)


if __name__=='__main__':
    check_eeg(validate())
