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

from data import SOURCE, EXPERT, LABELS, ROOT, DIGEST, OUT, OOD, CASE
from LEAF import TextConditionedQFormer
from load_config import load_instructions

def family(ds):
    if ds == CASE:
        return 'Motor'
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


def metrics(scores,y):
    pred=scores.argmax(1)
    cm=torch.bincount(y*scores.shape[1]+pred,minlength=scores.shape[1]**2).reshape(scores.shape[1],-1)
    recall=cm.diag()/cm.sum(1)
    return dict(bacc=recall.mean().item(),recall=recall.tolist(),confusion=cm.tolist())

