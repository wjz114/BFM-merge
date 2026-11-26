"""Evaluate sealed weights, sharing backbone features and identical predictions."""
import json
import torch
from banks import location
from data import BLIND, CASE, EXPERT, HERE, IV, LABELS, OOD, OUT, SOURCE, TASKS, dump, sha
from engine import MAIN, Model, backbone, contexts, inputs, metrics, read_batch
from integration import CASE_METHODS, METHODS

def wanted(track,d):
    if d==CASE:
        return ['case/'+m for m in CASE_METHODS]
    if track not in MAIN:
        return [d,'gast_mean/5']
    names=['source','joint10',*(f'{m}/{k}' for k in range(1,6) for m in METHODS)]
    if d in EXPERT:
        names.append(d)
    if track=='leaf' and d==IV:
        names.extend('case/'+m for m in CASE_METHODS)
    return names

def bank_for(track,seed):
    path=location(track,seed)
    receipt=json.loads(path.with_suffix('.json').read_text())
    assert sha(path)==receipt['bank_sha256']
    return torch.load(path,weights_only=True,mmap=True)

@torch.inference_mode()
def evaluate_one(model,bank,batch,ctx,d,track,device):
    groups={}
    aliases={}
    for name in wanted(track,d):
        ident=bank['variants'][name]
        aliases[name]=ident
        ref=bank['states'][ident]
        prefix=tuple(sorted((k,v) for k,v in ref.items() if not k.startswith('head.')))
        groups.setdefault(prefix,{})[ident]=ref
    y=batch['y'].to(device)
    # Reuse one device copy per dataset. Fixed encoder/head comparison independent of trial order.
    batch={k:v.to(device) for k,v in batch.items()}
    results={}
    prompt=ctx[d]
    blind=ctx['MI_Cho2017']
    matched=d in BLIND and LABELS[d]==['Left','Right']
    if matched:
        assert all(torch.equal(a,b) for a,b in zip(prompt,blind))
    for prefix,refs in groups.items():
        model.restore({k:bank['arrays'][v] for k,v in prefix})
        features=torch.cat([model.representations(inputs(batch,slice(i,i+96),device))
                            for i in range(0,len(y),96)])
        for ident,ref in refs.items():
            head={k:bank['arrays'][v] for k,v in ref.items() if k.startswith('head.')}
            model.restore(head)
            logits=torch.cat([model.head(chunk,prompt) for chunk in features.split(256)])
            row={'native':metrics(logits,y)}
            if d in BLIND:
                if matched:
                    row['blind']=row['native']
                else:
                    l,r=LABELS[d].index('Left'),LABELS[d].index('Right')
                    keep=(y==l)|(y==r)
                    bl=torch.cat([model.head(chunk,blind) for chunk in features[keep].split(256)])
                    row['blind']=metrics(bl,(y[keep]==r).long())
            results[ident]=row
        del features
    return {name:results[ident] for name,ident in aliases.items()}

def evaluate(track,split,device,release_hash=None):
    if split not in ('val','final'):
        raise ValueError(split)
    from contextlib import nullcontext
    from campaign import claim
    if split=='final' and release_hash!=sha(HERE/'release.json'):
        raise RuntimeError('Release mismatch')
    base=backbone(track).to(device).eval()
    ctx=contexts(TASKS+[CASE],device)
    names=TASKS+([CASE] if track=='leaf' else []) if track in MAIN else EXPERT
    model=Model(track,base,0).to(device).eval()
    banks=[bank_for(track,s) for s in range(3)]
    result={}
    for d in names:
        shard=OUT/'final'/track/f'{d}.json'
        if split=='final' and shard.exists():
            saved=json.loads(shard.read_text())
            if saved['release']!=release_hash:
                raise RuntimeError('Shard belongs to another release')
            result[d]=saved['seeds']
            continue
        with claim(track,d,release_hash) if split=='final' else nullcontext():
            batch=read_batch(base,track,d,split,device)
            result[d]=[evaluate_one(model,b,batch,ctx,d,track,device) for b in banks]
            if split=='final':
                dump(shard,dict(release=release_hash,seeds=result[d]))
        print(track,split,d,'scored',flush=True)
    path=HERE/'results'/('dev' if split=='val' else 'final')/f'{track}.json'
    if split=='final' and path.exists():
        raise FileExistsError(path)
    dump(path,result)

if __name__=='__main__':
    import argparse
    from engine import TRACKS,device_setup
    p=argparse.ArgumentParser()
    p.add_argument('track',choices=TRACKS)
    evaluate(p.parse_args().track,'val',device_setup())
