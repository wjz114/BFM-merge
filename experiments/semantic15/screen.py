import argparse
import json
import numpy as np
import torch

from data import HERE, OLD, OUT, SOURCE, EXPERT, LABELS
from experiment import development, ORDERS, METHODS, weights
from train import build, read, contexts, score
from prepare import dump
import sys
sys.path.append(str(HERE.parent/'semantic16'))
from gate1 import paired_gain


def describe(rows):
    def macro(r,tasks):
        return np.mean([r[t]['bacc'] for t in tasks]).item()
    summary={}
    for order,seq in ORDERS.items():
        prev=rows['source']['tasks']
        jumps=[]
        for i,d in enumerate(seq,1):
            r=rows[f'{order}/language/{i}']['tasks']
            jumps.append(r[d]['bacc']-prev[d]['bacc'])
            prev=r
        summary[order]=dict(sources=macro(prev,SOURCE),macro=macro(prev,SOURCE+EXPERT),
                            absorption=float(np.mean(jumps)),iv_new=max(prev[EXPERT[0]]['prediction_share'][2:]))
    summary['joint_mi']={d:rows['joint10']['tasks'][d] for d in SOURCE[:2]}
    return summary


def gains(arch,device):
    ctx=contexts(EXPERT,device)
    model=build(arch).to(device)
    result={}
    for d in EXPERT:
        x,y=read(d,'val',device)
        preds=[]
        for role in ['source',d]:
            model.load_state_dict(weights(arch,0,role,device))
            preds.append(score(model,{d:(x,y)},ctx)[1][d])
        groups=torch.load(OLD/'outputs/tokens'/f'{d}_val.pt',weights_only=True)['groups']
        if d=='EMO_SEED_3_seg4':
            arr=y.cpu().numpy()
            starts=np.r_[0,np.flatnonzero(arr[1:]!=arr[:-1])+1]
            assert np.array_equal(arr[starts],np.tile([2,1,0],15))
            groups=np.repeat(np.arange(15),np.diff(np.r_[starts[::3],len(arr)]))
        result[d]=paired_gain(y.cpu(),*preds,groups)
    return result


def decision(device):
    folder=OUT/'screen'
    probes={arch:json.loads((folder/f'{arch}_mean.json').read_text()) for arch in ['base','calibrated']}
    stats={a:describe(r) for a,r in probes.items()}
    def worst_mi(a):
        return max(max(r['prediction_share']) for r in stats[a]['joint_mi'].values())
    def avg(a,key):
        return np.mean([stats[a][o][key] for o in ORDERS])
    fixed=(worst_mi('calibrated')<.95 and (worst_mi('base')>.95 or worst_mi('calibrated')<worst_mi('base'))
           and avg('calibrated','iv_new')<=avg('base','iv_new') and avg('calibrated','macro')>=avg('base','macro'))
    arch='calibrated' if fixed else 'base'
    r=development(arch,0,device,'damped',['language'],SOURCE+EXPERT,folder/f'{arch}_damped.json')
    stats['damped']=describe(r)
    nontext='damped' if (avg('damped','sources')>avg(arch,'sources') and avg('damped','macro')>avg(arch,'macro')
                         and all(stats['damped'][o]['absorption']>0 for o in ORDERS)) else 'mean'
    rows=development(arch,0,device,nontext,METHODS,SOURCE+EXPERT,folder/'gates.json')
    g=gains(arch,device)
    src=np.mean([rows['source']['tasks'][d]['bacc'] for d in SOURCE])
    baseline=max(json.loads((OLD/'outputs/locked/seed0/qformer/source/development.json').read_text()),key=lambda v:v['macro'])['macro']
    gate1=src>=baseline and all(z['ci95'][0]>0 for z in g.values())
    sel=describe(rows)
    gate2=all(sel[o]['absorption']>0 and sel[o]['sources']>np.mean([1/len(LABELS[d]) for d in SOURCE]) for o in ORDERS)
    gate3=all(sel[o]['macro']>np.mean([rows[f'{o}/{m}/5']['tasks'][d]['bacc'] for d in SOURCE+EXPERT]) for o in ORDERS for m in ['manual','task_id','shuffle'])
    result=dict(arch=arch,nontext=nontext,probes=stats,gains=g,source=float(src),qformer=baseline,
                gates=list(map(bool,[gate1,gate2,gate3])))
    dump(HERE/'development_decision.json',result)
    print(arch,nontext,result['gates'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['base','calibrated','decision'])
    p.add_argument('gpu',type=int)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    device=torch.device('cuda',a.gpu)
    if a.action=='decision':
        decision(device)
    else:
        r=development(a.action,0,device,'mean',['language'],SOURCE+EXPERT,OUT/'screen'/f'{a.action}_mean.json')
        print(describe(r))
