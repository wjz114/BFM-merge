"""Evaluate frozen states after integration; no metrics enter the merger."""
import argparse
import json

import numpy as np
import torch

from data import OUT, SOURCE, EXPERT, OOD, LABELS, CKPT
from train import build, contexts, metrics, read
from merge import Integration, METHODS, nbytes

TASKS = SOURCE + EXPERT + OOD


def emotion_scores(logits,y,name):
    labels = LABELS[name]
    neg = [i for i,k in enumerate(labels) if k in ('Sad','Fear','Disgust')]
    neutral = labels.index('Neutral')
    happy = labels.index('Happy')
    grouped = torch.stack([logits[:,neg].logsumexp(1),logits[:,neutral],logits[:,happy]],1)
    broad = torch.zeros(len(labels),device=y.device,dtype=torch.long)
    broad[neutral],broad[happy] = 1,2
    subset = broad[y]==0
    inverse = torch.tensor(neg,device=y.device)
    neg_y = (y[subset,None]==inverse).long().argmax(1)
    return dict(coarse=metrics(grouped,broad[y]),negative=metrics(logits[subset][:,neg],neg_y))


@torch.inference_mode()
def evaluate(model,shared,patches,batches,ctx,weibo_groups):
    result = {}
    for d,(x,y) in batches.items():
        model.load_state_dict(patches.get(d,shared))
        logits = torch.cat([model(v.float(),ctx[d]) for v in x.split(192)])
        if not torch.isfinite(logits).all():
            raise ValueError(('nonfinite scores',d))
        entry = metrics(logits,y)
        if d in ('EMO_SEED_4_seg4','EMO_SEED_5_seg4'):
            entry.update(emotion_scores(logits,y,d))
        if d=='MI_Weibo2014':
            entry['subject_bacc']={}
            for group in sorted(set(weibo_groups)):
                mask = torch.tensor(np.asarray(weibo_groups)==group,device=y.device)
                entry['subject_bacc'][group] = metrics(logits[mask],y[mask])['bacc']
        result[d]=entry
    return result


def run(seed,device,methods,orders,model_root=OUT):
    arch = 'spectrum'
    root = model_root/f'seed{seed}'/arch
    load = lambda role:torch.load(root/role/'best.pt',map_location=device,weights_only=True)
    model = build(arch).to(device).eval()
    base = load('source')
    tower = torch.load(CKPT,map_location='cpu',weights_only=True)
    tower_bytes = nbytes(tower.values())
    del tower
    ctx = contexts(TASKS,device)
    head_bytes = nbytes(base.values())
    text_bytes = sum(nbytes(v) for v in ctx.values())
    batches = {d:read(d,'val',device,arch) for d in TASKS}
    wg = torch.load(OUT/'tokens/MI_Weibo2014_val.pt',weights_only=True)['groups']
    for method in methods:
        for order in orders:
            folder = root/'trajectory'/order
            folder.mkdir(parents=True,exist_ok=True)
            path = folder/f'{method}.json'
            arrivals = EXPERT if order=='main' else EXPERT[::-1]
            stages = []
            integration = Integration(base,ctx,method)
            for d in [None,*arrivals]:
                torch.cuda.synchronize(device)
                initial = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                if d is not None:
                    packet = load(d)
                    integration.add(d,packet)
                    del packet
                shared = integration.render()
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)-initial
                scores = evaluate(model,shared,integration.patches,batches,ctx,wg)
                del shared
                k = len(integration.seen)
                byte_counts = dict(shared_tower=tower_bytes,base_head=head_bytes,text=text_bytes,
                    transmitted=head_bytes if d else 0,cumulative_transmitted=k*head_bytes,
                    retained_server=tower_bytes+text_bytes+head_bytes+integration.retained(),
                    deployed=tower_bytes+head_bytes+text_bytes+(k*head_bytes if method=='patch' else 0),
                    peak_additional_cuda_bytes=peak)
                stages.append(dict(arrival=d,tasks=scores,bytes=byte_counts))
            path.write_text(json.dumps(stages,indent=2)+'\n')
            print(seed,method,order,'final',np.mean([scores[t]['bacc'] for t in SOURCE+EXPERT]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--orders',nargs='+',choices=['main','reverse'],default=['main','reverse'])
    p.add_argument('methods',nargs='+',choices=METHODS)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    run(args.seed,torch.device('cuda',args.gpu),args.methods,args.orders)
