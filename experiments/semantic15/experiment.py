"""Separate model integration from metric computation and isolated final readers."""
import json
import torch
from data import OUT, SOURCE, EXPERT, OOD, CKPT, OLD
from train import read, contexts, build
from merge import METHODS, Integration, nbytes
from evaluate import evaluate
from prepare import dump

TASKS=SOURCE+EXPERT+OOD
ORDERS={'main':EXPERT,'reverse':EXPERT[::-1]}


def weights(arch,seed,role,device):
    return torch.load(OUT/f'seed{seed}'/arch/role/'best.pt',weights_only=True,map_location=device)


def variants(arch,seed,device,ctx,nontext,methods):
    base=weights(arch,seed,'source',device)
    yield 'source',base,{},0
    yield 'joint10',weights(arch,seed,'joint10',device),{},0
    for order,seq in ORDERS.items():
        for method in methods:
            agg=Integration(base,{t:ctx[t] for t in SOURCE},method,nontext)
            for i,d in enumerate(seq,1):
                agg.ctx[d]=ctx[d]
                agg.add(d,weights(arch,seed,d,device))
                yield f'{order}/{method}/{i}',agg.render(),agg.patches.copy(),agg.retained()


def ledger(shared,ctx,base_bytes,key,retained):
    head=nbytes(shared.values())
    text=nbytes(v for pair in ctx.values() for v in pair)
    k=0 if '/' not in key else int(key.split('/')[-1])
    patch='/patch/' in key
    return dict(tower=base_bytes,head=head,text=text,transmit=head if k else 0,
                total_transmit=k*head,deployed=base_bytes+text+head*(1+k*patch),
                server=base_bytes+text+head+retained,
                with_arrived_heads=base_bytes+text+head*(k+1))


@torch.inference_mode()
def development(arch,seed,device,nontext,methods,tasks,path):
    ctx=contexts(TASKS,device)
    b={t:read(t,'val',device) for t in tasks}
    wg=(torch.load(OLD/'outputs/tokens/MI_Weibo2014_val.pt',weights_only=True)['groups']
        if 'MI_Weibo2014' in tasks else [])
    model=build(arch).to(device).eval()
    tower_bytes=nbytes(torch.load(CKPT,weights_only=True,map_location='cpu').values())
    results={}
    for key,shared,patches,retained in variants(arch,seed,device,ctx,nontext,methods):
        results[key]=dict(tasks=evaluate(model,shared,patches,b,ctx,wg),
                          bytes=ledger(shared,ctx,tower_bytes,key,retained))
    dump(path,results)
    return results
