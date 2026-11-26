"""Weight-only consolidation. This module consumes no EEG, predictions or labels."""
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from data import CASE, HERE, IV, SOURCE
from head import anchors
from relations import frames, root_pair

METHODS=('arithmetic','ties','dare_ties','tsv_global','blockwise','naive','no_transport',
         'gast_mean','gast_tsv','gast_task_id','gast_shuffle','gast_manual')
CASE_METHODS=('naive','explicit','s12_tsv0.85_soft_0.5_0.35','gast_tikhonov')

def polar(matrix):
    u,_,v=torch.linalg.svd(matrix,full_matrices=False)
    return u@v

def tsv(deltas, energy=.95):
    if len(deltas)==1:
        return deltas[0]
    left,values,right=[],[],[]
    cap=max(1,min(deltas[0].shape)//len(deltas))
    for delta in deltas:
        if not delta.count_nonzero():
            continue
        u,s,v=torch.linalg.svd(delta,full_matrices=False)
        rank=cap
        if energy<1:
            rank=min(cap,int(torch.searchsorted(s.square().cumsum(0),energy*s.square().sum()))+1)
        left.append(u[:,:rank])
        right.append(v[:rank])
        values.append(s[:rank])
    if not values:
        return torch.zeros_like(deltas[0])
    return (polar(torch.cat(left,1))*torch.cat(values))@polar(torch.cat(right))

def protected(base, deltas, readout, rank, scale):
    ordered=[deltas[t] for t in sorted(deltas)]
    u=torch.linalg.svd(readout,full_matrices=False).U[:,:rank]
    conservative=sum(ordered)/(len(ordered)+1)
    sv=tsv(ordered)
    return base+u@(u.T@conservative)+scale*(sv-u@(u.T@sv))

def transport(merged, expert, ridge=.02):
    a=merged/merged.norm().clamp_min(1e-12)
    b=expert/expert.norm().clamp_min(1e-12)
    gram=a@a.T
    reg=ridge*gram.diag().mean()
    return torch.linalg.solve(gram+torch.eye(len(gram),device=a.device,dtype=a.dtype)*reg,a@b.T)

def tikhonov(gram,y,source_count,tau=.35):
    root=y.new_ones(len(y))
    root[:source_count]=math.sqrt(.5)
    s,u=torch.linalg.eigh(root[:,None]*gram*root)
    s=s.clamp_min(0)
    return root[:,None]*((u*(s/(s.square()+tau**2)))@(u.T@(root[:,None]*y)))

def ties(deltas,density=.5,gain=.7):
    a=torch.stack([v.flatten() for v in deltas])
    k=max(1,round(a.shape[1]*density))
    threshold=a.abs().kthvalue(a.shape[1]-k+1,1,keepdim=True).values
    a=a.masked_fill(a.abs()<threshold,0.)
    agree=(a.sign()==a.sum(0).sign())&(a!=0)
    return (gain*(a*agree).sum(0)/agree.sum(0).clamp_min(1)).reshape_as(deltas[0])

def dropped(delta,task,key):
    salt=int.from_bytes(hashlib.sha256((task+'|'+key).encode()).digest()[:8],'little')
    gen=torch.Generator(device=delta.device).manual_seed(salt)
    mask=torch.rand(delta.shape,device=delta.device,generator=gen)>=.5
    return 2*delta*mask

def relation(tasks,ctx,control):
    device=ctx[tasks[0]][0].device
    phys,rel=frames(tasks,ctx,'language' if control=='explicit' else control,device)
    if control=='explicit':
        desc=torch.from_numpy(np.load(HERE.parent/'semantic15/case_study/descriptors.npy')).to(device)
        offset=0
        for d in tasks:
            prompt,labels=ctx[d]
            size=len(labels)
            if d in (CASE,IV):
                changed=labels.clone()
                changed[2]=desc[0 if d==CASE else 1]
                m=anchors((prompt,changed))
                block=phys[offset:offset+size]
                rel[offset:offset+size]=root_pair(block@block.T)[0]@root_pair(m@m.T)[1]@m
            offset+=size
    return phys,rel@rel.T

def geometries(track,base,source_anchors):
    """Projection, source readout span, rank, attention and direct linear response layout."""
    def blocks(key,h):
        return (base[key]@source_anchors.T).reshape(-1,h,len(source_anchors)).transpose(0,1).reshape(h,-1)
    def kv(key,h):
        return base[key][h:].T
    if track=='leaf':
        att='head.attend.in_proj_weight'
        span=torch.cat([blocks('head.bands.weight',96),blocks('head.readout.weight',96)],1)
        yield 'head.project.weight',span,16,att,'head.bands.weight',6
        att='head.tower_head.attention.in_proj_weight'
        yield 'head.tower_head.tokens.weight',kv(att,128),24,att,None,0
    elif track=='cb':
        yield 'head.spatial_proj.weight',blocks('head.spatial_readout.weight',32),12,None,'head.spatial_readout.weight',65
        att='head.attention.in_proj_weight'
        yield 'head.tokens.weight',kv(att,128),24,att,None,0
    else:
        att='head.attention.in_proj_weight'
        direct='head.global_readout.weight'
        span=torch.cat([base[direct][:160]@source_anchors.T,kv(att,160)],1)
        yield 'head.tokens.weight',span,24,att,direct,1

@torch.no_grad()
def merge(track,base,experts,ctx,method):
    seen=sorted(experts)
    if not seen:
        return base.copy()
    tasks=SOURCE+seen
    n=len(seen)
    states={**{d:base for d in SOURCE},**experts}
    query_tsv=method=='s12_tsv0.85_soft_0.5_0.35'
    is_gast=method.startswith('gast') or method=='no_transport'
    semantic=is_gast or method in ('naive','explicit') or query_tsv
    text_keys={k for k,w in base.items() if k.startswith('head.') and w.ndim==2 and w.shape[1]==768}
    sem_keys={k for k in text_keys if not (query_tsv and 'query' in k)}
    merged={}
    for k,w in base.items():
        ds=[experts[d][k]-w for d in seen]
        if semantic and k in sem_keys:
            continue
        if method=='arithmetic':
            update=(.30 if track=='cb' else .35)*sum(ds)
        elif method in ('ties','dare_ties'):
            if method=='dare_ties':
                ds=[dropped(a,d,k) for a,d in zip(ds,seen)]
            update=ties(ds)
        elif method=='tsv_global':
            update=tsv(ds,1.) if w.ndim==2 else sum(ds)/n
        elif method=='gast_tsv' and k.startswith('top.'):
            update=(.40 if track=='cb' else .50)*tsv(ds)
        elif query_tsv and k.startswith('head.'):
            update=.85*tsv(ds) if w.ndim==2 and min(w.shape)>=2*n else ties(ds,.8,.8)
        else:
            divisor=math.sqrt(n+1) if method=='blockwise' and k in text_keys else n+1
            update=sum(ds)/divisor
        merged[k]=w+update
    if not semantic:
        return merged
    readout_ops={}
    if is_gast:
        source_anchors=torch.cat([anchors(ctx[d]) for d in SOURCE])
        scale={'cb':.60,'frozen':.65}.get(track,.55)
        for key,span,rank,att,direct,blocks in geometries(track,base,source_anchors):
            w=base[key]
            merged[key]=protected(w,{d:experts[d][key]-w for d in seen},span,rank,scale)
            if method=='no_transport':
                continue
            ops={d:transport(merged[key],st[key]) for d,st in states.items()}
            h=len(w)
            if att:
                def align(d):
                    original=states[d][att]
                    return torch.cat([original[:h],original[h:]@ops[d].T])
                w0=align(SOURCE[0])
                merged[att]=w0+sum(align(d)-w0 for d in seen)/(n+1)
            if direct:
                readout_ops[direct]=ops,blocks,h
    controls={'gast_task_id':'task_id','gast_shuffle':'shuffle','gast_manual':'manual','explicit':'explicit'}
    phys,gram=relation(tasks,ctx,controls.get(method,'language'))
    for key in sorted(sem_keys):
        ys=[]
        for d in tasks:
            a=anchors(ctx[d])
            raw=states[d][key]@a.T
            if key in readout_ops:
                ops,b,h=readout_ops[key]
                linear=raw[:b*h].reshape(b,h,-1)
                aligned=(ops[d]@linear).reshape(b*h,-1)
                raw=torch.cat([aligned,raw[b*h:]])
            ys.append((raw-base[key]@a.T).T)
        targets=torch.cat(ys)
        if (query_tsv or method=='gast_tikhonov') and 'query' not in key:
            coeff=tikhonov(gram,targets,sum(len(ctx[d][1]) for d in SOURCE))
        else:
            eye=torch.eye(len(gram),device=gram.device,dtype=gram.dtype)
            coeff=torch.linalg.solve(gram+.1*eye,targets)
        merged[key]=base[key]+coeff.T@phys
    return merged
