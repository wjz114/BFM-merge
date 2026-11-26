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

from data import SOURCE, EXPERT, LABELS, ROOT, DIGEST, OUT
from LEAF import TextConditionedQFormer
from load_config import load_instructions

def family(ds):
    return {'MI':'Motor','EMO':'Emotion','SSVEP':'SSVEP','CS':'Speech','ADHD':'ADHD_AliMotie','Workload':'Workload'}[ds.split('_')[0]]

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

class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=TextConditionedQFormer(8,256,256,n_layers=4,text_dim=768,max_tokens=20)

    def forward(self,x,ctx):
        prompt,labels=ctx
        instruction=F.normalize(prompt+F.normalize(labels.mean(0),dim=0),dim=0)
        return F.normalize(self.encoder(x,instruction.expand(len(x),-1)))@labels.T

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

class TemporalEvidence(nn.Module):
    """Attend to synchronized Tower branches, preserving relative time and covariance."""
    def __init__(self):
        super().__init__()
        width = 32
        self.local = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 96), nn.GELU())
        self.spatial = nn.Linear(512, width, bias=False)
        self.query = nn.Linear(768, 96, bias=False)
        self.attention = nn.MultiheadAttention(96, 4, batch_first=True)
        self.readout = nn.Linear(768, 96 + width * 4 + width * (width + 1) // 2, bias=False)
        row, col = torch.triu_indices(width, width)
        self.register_buffer('row', row, persistent=False)
        self.register_buffer('col', col, persistent=False)

    def forward(self, x, ctx):
        x = torch.cat(x.chunk(2, dim=1), dim=-1)
        a = anchors(ctx)
        t = self.local(x)
        q = self.query(a).expand(len(x), -1, -1)
        attended, weights = self.attention(q, t, t)
        spatial = self.spatial(x)
        phase = F.adaptive_avg_pool1d(spatial.transpose(1,2), 4).flatten(1)
        centered = spatial - spatial.mean(1, keepdim=True)
        cov = torch.einsum('bct,bti,btj->bcij', weights, centered, centered)
        upper = cov[:, :, self.row, self.col]
        features = torch.cat([F.layer_norm(attended,(96,)),
                              F.layer_norm(phase,(phase.shape[-1],))[:,None].expand(-1,len(a),-1),
                              F.layer_norm(upper,(upper.shape[-1],))], dim=-1)
        return torch.einsum('bch,ch->bc',features,self.readout(a))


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


def build(arch):
    if arch == 'spectrum':
        return SpectralEvidence()
    if arch == 'temporal':
        return TemporalEvidence()
    return Baseline() if arch=='qformer' else Evidence(arch=='moments')

def read(ds,split,device,arch=None):
    batch=torch.load(OUT/'tokens'/f'{ds}_{split}.pt',map_location='cpu',weights_only=True)
    assert batch['tower']==DIGEST
    tokens = batch['tokens']
    if arch == 'spectrum':
        extra = torch.load(OUT/'spectrum'/f'{ds}_{split}.pt',weights_only=True)
        tokens = torch.cat([tokens,extra],dim=1)
    return tokens.to(device),batch['y'].to(device)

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
    tasks=SOURCE if role=='source' else SOURCE+EXPERT if role=='joint12' else SOURCE+[d for d in EXPERT if d!='CS_BCIC_Speech'] if role=='joint11' else [role]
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
            if arch=='qformer':
                loss=F.cross_entropy(pred,y[idx])
            else:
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

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--arch',choices=['first','moments','qformer','temporal','spectrum'],required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('roles',choices=['source','joint12','joint11',*EXPERT],nargs='+')
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    for role in args.roles:
        run(args.arch,args.seed,torch.device('cuda',args.gpu),role)
