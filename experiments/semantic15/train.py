"""Balanced source, independent expert and joint training from cached clean Tower tokens."""
import argparse
import copy
import json
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import SOURCE, EXPERT, LABELS, ROOT, DIGEST, OUT, OOD, OLD
from LEAF import TextConditionedQFormer
from load_config import load_instructions

def family(ds):
    return {'MI':'Motor','EMO':'Emotion','SSVEP':'SSVEP','ADHD':'ADHD_AliMotie','Workload':'Workload'}[ds.split('_')[0]]

def contexts(tasks, device):
    base=ROOT/'text_embeddings'
    bank=dict(zip((base/'mpnet-base.txt').read_text().splitlines(), np.load(base/'mpnet-base.npy'),strict=True))
    instructions=load_instructions()
    result={}
    for d in tasks:
        texts=[instructions[family(d)][0],*LABELS[d]]
        emb=F.normalize(torch.tensor(np.stack([bank[k] for k in texts]),device=device).float())
        result[d]=(emb[0],emb[1:])
    return result

def anchors(ctx):
    prompt,labels=ctx
    centered=F.normalize(labels-labels.mean(0))
    # A shared family component lets different candidate sets retain task context.
    return F.normalize(centered+0.35*labels+0.35*prompt)

class Evidence(nn.Module):
    def __init__(self,moments):
        super().__init__()
        self.moments=moments
        h=128
        self.query=nn.Linear(768,h)
        self.tokens=nn.Linear(256,h)
        self.attention=nn.MultiheadAttention(h,4,batch_first=True)
        self.norm=nn.LayerNorm(h)
        self.readout=nn.Linear(768,h*(2 if moments else 1),bias=False)

    def forward(self,x,ctx):
        a=anchors(ctx)
        q=self.query(a).expand(len(x),-1,-1)
        t=self.tokens(x)
        local,weights=self.attention(q,t,t,need_weights=self.moments)
        features=self.norm(local)
        if self.moments:
            mean=weights@t
            var=(weights@t.square()-mean.square()).clamp_min(1e-6).log()
            features=torch.cat([features,F.layer_norm(var,(var.shape[-1],))],dim=-1)
        return torch.einsum('bch,ch->bc',features,self.readout(a))*2

class SpectralEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        from spectrum import BANDS, FEATURES, WORDS
        self.band_count = len(BANDS)
        self.words = WORDS
        self.features = FEATURES
        self.tower_head = Evidence(True)
        self.project = nn.Linear(FEATURES, 96)
        self.band_embedding = nn.Parameter(torch.randn(len(BANDS),96)*0.05)
        self.query = nn.Linear(768,96)
        self.attend = nn.MultiheadAttention(96,4,batch_first=True)
        self.readout = nn.Linear(768,96,bias=False)
        self.bands = nn.Linear(768, len(BANDS)*96, bias=False)

    def forward(self,x,ctx):
        n = self.band_count * self.words
        eeg = x[:,-n:].reshape(len(x), self.band_count, -1)[:,:,:self.features]
        proj = self.project(eeg) + self.band_embedding
        a = anchors(ctx)
        q = self.query(a).expand(len(x),-1,-1)
        local,_ = self.attend(q,proj,proj,need_weights=False)
        residual = torch.einsum('bch,ch->bc',F.layer_norm(local,(96,)),self.readout(a))
        band_score = F.layer_norm(proj,(96,)).flatten(1) @ self.bands(a).T
        return self.tower_head(x[:,:-n],ctx) + residual + band_score


class Calibrated(SpectralEvidence):
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.offset = nn.Parameter(torch.zeros(()))
        self.bias_map = nn.Linear(768,1,bias=False)
        nn.init.zeros_(self.bias_map.weight)

    def forward(self,x,ctx):
        raw = super().forward(x,ctx)
        centered = raw - raw.mean(1, keepdim=True)
        # Balanced candidates give each one-vs-rest prior odds 1/(C-1).
        bias = self.bias_map(anchors(ctx)).flatten()
        return self.log_scale.clamp(-3,3).exp()*centered + bias - bias.mean() + self.offset - math.log(len(bias)-1)


def build(arch):
    if arch == 'calibrated':
        return Calibrated()
    if arch != 'base':
        raise ValueError(arch)
    return SpectralEvidence()


def read(ds,split,device,arch=None):
    if ds not in SOURCE+EXPERT+OOD or split not in ('train','val') or (ds in OOD and split=='train'):
        raise ValueError((ds,split))
    root = OUT if ds=='MI_HighGamma' else OLD/'outputs'
    batch = torch.load(root/'tokens'/f'{ds}_{split}.pt',weights_only=True)
    assert batch['tower']==DIGEST
    extra = torch.load(root/'spectrum'/f'{ds}_{split}.pt',weights_only=True)
    return torch.cat([batch['tokens'],extra],dim=1).to(device),batch['y'].to(device)

def metrics(scores,y):
    pred=scores.argmax(1)
    cm=torch.bincount(y*scores.shape[1]+pred,minlength=scores.shape[1]**2).reshape(scores.shape[1],-1)
    recall=cm.diag()/cm.sum(1)
    return dict(bacc=recall.mean().item(),recall=recall.tolist(),confusion=cm.tolist())

@torch.inference_mode()
def score(model,batches,ctx):
    model.eval()
    results,pred={},{}
    for d,(x,y) in batches.items():
        logits=torch.cat([model(v.float(),ctx[d]) for v in x.split(256)])
        if not torch.isfinite(logits).all():
            raise ValueError(d)
        results[d]=metrics(logits,y)
        pred[d]=logits.cpu()
    return results,pred

def run(arch,seed,device,role,model_root=OUT):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    if role not in ['source','joint10',*EXPERT]:
        raise ValueError(role)
    tasks = SOURCE if role=='source' else SOURCE+EXPERT if role=='joint10' else [role]
    folder=model_root/f'seed{seed}'/arch/role
    folder.mkdir(parents=True,exist_ok=True)
    ctx=contexts(tasks,device)
    model=build(arch).to(device)
    if role in EXPERT:
        model.load_state_dict(torch.load(folder.parent/'source'/'best.pt',weights_only=True,map_location=device))
    opt=torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=0.01)
    train={d:read(d,'train',device,arch) for d in tasks}
    val={d:read(d,'val',device,arch) for d in tasks}
    pools={d:[np.flatnonzero(train[d][1].cpu().numpy()==c) for c in range(len(LABELS[d]))] for d in tasks}
    best=-1
    trace=[]
    if role in EXPERT:
        before,logits=score(model,val,ctx)
        torch.save(logits,folder/'source_logits.pt')
        (folder/'before.json').write_text(json.dumps(before))
    for r in range(1,385):
        model.train()
        for d in tasks:
            idx=np.concatenate([rng.choice(pool,n) for pool,n in zip(pools[d],np.bincount((np.arange(48)+r)%len(pools[d]), minlength=len(pools[d])))])
            rng.shuffle(idx)
            x,y=train[d]
            pred=model(x[idx].float(),ctx[d])
            loss=F.binary_cross_entropy_with_logits(pred,F.one_hot(y[idx],len(LABELS[d])).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if r in (96,192,384):
            result,logits=score(model,val,ctx)
            macro=np.mean([v['bacc'] for v in result.values()]).item()
            trace.append(dict(round=r,macro=macro,tasks=result))
            if macro>best:
                torch.save(model.state_dict(),folder/'best.pt')
                torch.save(logits,folder/'val_logits.pt')
                best=macro
            print(role,arch,r,macro,{d:round(v['bacc'],4) for d,v in result.items()},flush=True)
            (folder/'development.json').write_text(json.dumps(trace,indent=2)+'\n')
    return folder

