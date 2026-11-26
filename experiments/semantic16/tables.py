"""Expand per-stage JSON into comparable trajectory and arrival rows."""
import csv
import json
from pathlib import Path

import numpy as np

from data import SOURCE, EXPERT, OOD, LABELS
from merge import METHODS

TASKS=SOURCE+EXPERT+OOD


def mean(tasks,rows):
    return float(np.mean([rows[t]['bacc'] for t in tasks]))


def recovery(value,base,teacher):
    return (value-base)/(teacher-base) if teacher>base else None


def save_csv(path,rows):
    rows=list(rows)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def development(root):
    load=lambda path:json.loads(path.read_text())
    selected=lambda role:max(load(root/role/'development.json'),key=lambda r:r['macro'])['tasks']
    experts={d:selected(d)[d]['bacc'] for d in EXPERT}
    joint=selected('joint12')
    arrival_rows,task_rows,summary=[],[],[]
    for order in ('main','reverse'):
        for method in METHODS:
            rows=load(root/'trajectory'/order/f'{method}.json')
            assert len(rows)==8 and all(set(r['tasks'])==set(TASKS) for r in rows)
            initial=rows[0]['tasks']
            seen=[]
            for i,r in enumerate(rows):
                scores=r['tasks']
                previous=rows[max(0,i-1)]['tasks']
                d=r['arrival']
                if d:
                    b=scores[d]['bacc']
                    base=initial[d]['bacc']
                    arrival_rows.append(dict(order=order,method=method,stage=i,arrival=d,
                        bacc=b,jump=b-previous[d]['bacc'],expert_recovery=recovery(b,base,experts[d]),
                        joint_recovery=recovery(b,base,joint[d]['bacc']),source_macro=mean(SOURCE,scores),
                        prior_macro_change=mean(seen,scores)-mean(seen,previous) if seen else None))
                    seen.append(d)
                for t in TASKS:
                    row=scores[t]
                    task_rows.append(dict(order=order,method=method,stage=i,arrival=d,task=t,bacc=row['bacc'],
                        delta=row['bacc']-previous[t]['bacc'],retention=row['bacc']-initial[t]['bacc'],
                        forgetting=max(old['tasks'][t]['bacc'] for old in rows[:i+1])-row['bacc'],
                        foot_recall=row['recall'][LABELS[t].index('Foot')] if 'Foot' in LABELS[t] else None,
                        coarse=row.get('coarse',{}).get('bacc'),negative=row.get('negative',{}).get('bacc'),
                        recall=json.dumps(row['recall']),subject_bacc=json.dumps(row.get('subject_bacc',{})),
                        **r['bytes']))
            final=rows[-1]['tasks']
            summary.append(dict(order=order,method=method,macro12=mean(SOURCE+EXPERT,final),
                    sources=mean(SOURCE,final),experts=mean(EXPERT,final),ood=mean(OOD,final),
                    absorption=np.mean([r['jump'] for r in arrival_rows if r['method']==method and r['order']==order])))
    save_csv(root/'arrival.csv',arrival_rows)
    save_csv(root/'stages.csv',task_rows)
    save_csv(root/'summary.csv',summary)
    return summary
