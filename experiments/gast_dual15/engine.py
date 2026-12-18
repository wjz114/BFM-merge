"""Shared EEG encoding, foldable model, and deterministic validation selection."""
import copy
import math
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import CASE, CKPT, DATA, EXPERT, HERE, LABELS, OOD, OUT, SOURCE, TASKS, dump, get_blocks, row_sha, sha
import json
from head import contexts, metrics, SpectralEvidence
from spectrum import spectral_features
from features import forward_mid10, forward_top2_check
from leaf_top import DualBranchNeuralHead, LoRAMatrix, TopTowerLoRA, load_pretrained_tower
from cb_top import CBraModSemanticHead, TopCBraModLoRA, load_pretrained_cbramod

MAIN = ('leaf','cb')
DEPTH = ('frozen','top','tokenizer')
TRACKS = MAIN + DEPTH

def device_setup():
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1') or torch.cuda.device_count()!=1:
        raise RuntimeError('Bind exactly physical GPU 0 or GPU 1')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    return torch.device('cuda:0')

def backbone(track):
    return load_pretrained_cbramod() if track=='cb' else load_pretrained_tower()

def patches(x):
    b,c,t=x.shape
    if c!=65 or t%200:
        raise ValueError(x.shape)
    return x.reshape(b,c,t//200,200)

def cb_mid(base,x):
    h=base.patch_embedding(patches(x))
    for layer in base.encoder.layers[:10]:
        h=layer(h)
    return h

class Model(nn.Module):
    def __init__(self, track, base, rank):
        super().__init__()
        self.track=track
        if track=='cb':
            self.top=TopCBraModLoRA(base,rank=rank,alpha=max(1,rank))
            self.head=CBraModSemanticHead()
        else:
            self.top=TopTowerLoRA(base,rank=rank,alpha=max(1,rank))
            self.head=SpectralEvidence() if track=='leaf' else DualBranchNeuralHead()
        if track=='tokenizer':
            self.prefix=copy.deepcopy(base)
            del self.prefix.mask_transformer.layers[10:]
            del self.prefix.next_transformer.layers[10:]
            self.prefix.tokenizer.requires_grad_(bool(rank))

    def train(self, mode=True):
        super().train(mode)
        if self.track=='tokenizer':
            self.prefix.eval()
            self.prefix.tokenizer.train(mode)
            self.prefix.tokenizer.enc_conv[2].eval()
        return self

    def representations(self, inputs):
        x, spec=inputs
        if self.track=='tokenizer':
            x=forward_mid10(self.prefix,x.float())
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.track=='cb'):
            h=self.top(x)
        h=h.float()
        if self.track=='leaf':
            h=torch.cat([h,spec.float()],dim=1)
        return h

    def forward(self, inputs, ctx):
        return self.head(self.representations(inputs),ctx)

    @torch.no_grad()
    def snapshot(self):
        state={'head.'+k:v.detach().cpu().clone() for k,v in self.head.state_dict().items()}
        if self.track!='frozen':
            for name,m in self.top.named_modules():
                if isinstance(m,LoRAMatrix):
                    state['top.'+name+'.w0']=m.weight().detach().cpu().clone()
        if self.track=='tokenizer':
            state.update({'prefix.tokenizer.'+k:v.detach().cpu().clone()
                          for k,v in self.prefix.tokenizer.named_parameters()})
        return state

    def restore(self,state):
        mapping=self.state_dict()
        with torch.no_grad():
            for k,v in state.items():
                mapping[k].copy_(v)

@torch.inference_mode()
def parity(track, base, device):
    torch.manual_seed(593)
    base.to(device).eval()
    model=Model(track,base,16).to(device).eval()
    x=torch.randn(3,65,800,device=device)
    if track=='cb':
        mid=cb_mid(base,x)
        ref=base(patches(x))
    else:
        mid=forward_mid10(base,x)
        ref=base(x)
    error=float((model.top(mid)-ref).abs().max())
    if not error<1e-4:
        raise ValueError(('zero LoRA equivalence',track,error))
    print('equivalence',track,error,flush=True)
    return error

@torch.no_grad()
def read_batch(base,track,name,split,device):
    if split=='final':
        from campaign import require_final
        require_final(track,name)
    manifest=json.loads((HERE/'split_sha256.json').read_text())[name][split]
    ds='MI_HighGamma' if name==CASE else name
    total=sum(manifest['groups'].values())
    buf={}
    offset=0
    with h5py.File(DATA/f'{ds}.h5') as f:
        blocks=list(get_blocks(f,name,split))
        if row_sha(blocks)!=manifest:
            raise ValueError(('split changed',name,split))
        for x,y,rows,g in blocks:
            for begin in range(0,len(rows),64):
                idx=rows[begin:begin+64]
                sl=slice(idx[0],idx[-1]+1)
                eeg=torch.from_numpy(x[sl][idx-idx[0]]).to(device).float()
                target=torch.from_numpy(y[sl].reshape(-1)[idx-idx[0]].astype('int64'))
                tensors={'y':target}
                if track=='tokenizer':
                    tensors['x']=eeg
                elif track=='cb':
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        tensors['x']=cb_mid(base,eeg).half()
                else:
                    tensors['x']=forward_mid10(base,eeg).half()
                    if track=='leaf':
                        tensors['spec']=spectral_features(eeg,200).half()
                for key,item in tensors.items():
                    if key not in buf:
                        buf[key]=torch.empty((total,*item.shape[1:]),dtype=item.dtype)
                    buf[key][offset:offset+len(idx)].copy_(item)
                offset+=len(idx)
    assert offset==total and buf['y'].unique().tolist()==list(range(len(LABELS[name])))
    return buf

def inputs(batch, ix, device):
    return (batch['x'][ix].to(device),batch['spec'][ix].to(device) if 'spec' in batch else None)

@torch.inference_mode()
def score(model,batch,ctx,device,blind=None):
    scores=[]
    alternate=[]
    model.eval()
    for i in range(0,len(batch['y']),96):
        h=model.representations(inputs(batch,slice(i,i+96),device))
        scores.append(model.head(h,ctx))
        if blind is not None and not torch.equal(ctx[1],blind[1]):
            alternate.append(model.head(h,blind))
    lg=torch.cat(scores)
    y=batch['y'].to(device)
    result={'native':metrics(lg,y)}
    if blind is not None:
        bl=torch.cat(alternate) if alternate else lg
        # blind callers supply native label indices separately for noncanonical order
        ia,ib=blind_indices(ctx,blind)
        mask=(y==ia)|(y==ib)
        result['blind']=metrics(bl[mask],(y[mask]==ib).long())
    return result

def blind_indices(ctx,blind):
    return tuple(int(torch.argmax(ctx[1]@row)) for row in blind[1])

def dest(track,seed,role):
    return OUT/'fit'/track/f'seed{seed}'/f'{role}.pt'

def roles(track):
    return ['source',*EXPERT]+(['joint10'] if track in MAIN else [])+([CASE] if track=='leaf' else [])

def fit(track,seed,role,base,batches,ctx,device):
    path=dest(track,seed,role)
    tracefile=path.with_suffix('.json')
    if tracefile.exists():
        assert sha(path)==json.loads(tracefile.read_text())['sha256']
        return
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    tasks=SOURCE if role=='source' else SOURCE+EXPERT if role=='joint10' else [role]
    specialist=role not in ('source','joint10')
    rank=0 if track=='frozen' else (32 if role=='joint10' else 16)
    model=Model(track,base,rank).to(device)
    if specialist:
        model.restore(torch.load(dest(track,seed,'source'),weights_only=True))
    groups=[dict(params=model.head.parameters(),lr=.0005)]
    if rank:
        groups.append(dict(params=model.top.parameters(),lr=.0003 if specialist else .0005))
    if track=='tokenizer':
        groups.append(dict(params=model.prefix.tokenizer.parameters(),lr=.0005 if specialist else .001))
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    pools={d:[np.flatnonzero(batches[d,'train']['y'].cpu().numpy()==j) for j in range(len(LABELS[d]))] for d in tasks}
    best=-1
    history=[]
    for r in range(1,385):
        model.train()
        opt.zero_grad(set_to_none=True)
        for d in tasks:
            counts=np.bincount((np.arange(48)+r)%len(pools[d]),minlength=len(pools[d]))
            idx=np.concatenate([rng.choice(pool,n) for pool,n in zip(pools[d],counts)])
            rng.shuffle(idx)
            batch=batches[d,'train']
            lg=model(inputs(batch,idx,device),ctx[d])
            target=F.one_hot(batch['y'][idx].to(device),len(pools[d])).float()
            (F.binary_cross_entropy_with_logits(lg,target)/len(tasks)).backward()
        opt.step()
        if r in (96,192,384):
            vals={d:score(model,batches[d,'val'],ctx[d],device)['native']['bacc'] for d in tasks}
            val=float(np.mean(list(vals.values())))
            history.append(dict(round=r,validation=vals,macro=val))
            if val>best:
                best=val
                best_round=r
                state=model.snapshot()
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)
    dump(tracefile,dict(history=history,round=best_round,sha256=sha(path)))
    print(track,seed,role,best_round,round(best,5),flush=True)
