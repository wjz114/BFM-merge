"""Experiment-local development splits and immutable self-supervised token cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from LEAF import Tower
from load_config import build_model_config, load_targets, load_yaml

DATA = Path('/home/jingzhou/data/LEAF/Downstream')
CKPT = ROOT.parents[1] / 'LEAF/checkpoints/leaf-v1.0-pretrain.ckpt'
DIGEST = 'bd5c29ddc047d0765fe72cbd4ee5e95b2bba37dd8632c2bfd31185fc010163ee'
OUT = HERE / 'outputs'
SOURCE = ['MI_OpenBMI','MI_Cho2017','EMO_SEED_4_seg4','EMO_SEED_5_seg4','SSVEP_OpenBMI']
EXPERT = ['MI_HighGamma','MI_BCIC_IV2a','MI_BCIC_Upperlimb','EMO_SEED_3_seg4','Workload','CS_BCIC_Speech','ADHD_AliMotie']
OOD = ['MI_PhysioNet','MI_ShanghaiU','MI_Shin2017A','MI_Weibo2014']
LABELS = {k:v for k,v in load_targets().items() if k in SOURCE+EXPERT+OOD}
LABELS.update(MI_HighGamma=['Left','Right','Foot'],MI_Weibo2014=['Left','Right'],MI_ShanghaiU=['Left','Right'])
TRAIN_SUBS = dict(MI_OpenBMI=42,MI_Cho2017=40,SSVEP_OpenBMI=42,MI_HighGamma=10,MI_BCIC_IV2a=7,
                  MI_BCIC_Upperlimb=11,Workload=32,MI_PhysioNet=80,MI_ShanghaiU=20,MI_Shin2017A=22)


WEIBO_DEV = ('S01','S02','S03','S04','S05')
WEIBO_FINAL = ('S06','S07','S08','S09','S10')


def blocks(f, name, split):
    if split not in ('train','val') or (name in OOD and split=='train'):
        raise ValueError((name, split))
    if 'trainX' in f:
        prefix = 'train' if split=='train' else 'valid'
        yield f[prefix+'X'], f[prefix+'Y'], np.arange(len(f[prefix+'X'])), prefix
        return
    subjects = list(f)
    if name=='MI_Weibo2014':
        if tuple(subjects) != WEIBO_DEV + WEIBO_FINAL:
            raise ValueError(('unexpected Weibo identities', subjects))
        for subject in WEIBO_DEV:
            x, y = f[subject]['X'], f[subject]['Y']
            yield x, y, np.arange(len(y)), subject
        return
    offset = 0
    for subject in subjects[:TRAIN_SUBS.get(name, len(subjects))]:
        x,y = f[subject]['X'],f[subject]['Y']
        if name=='CS_BCIC_Speech':
            idx = np.arange(250) if split=='train' else np.arange(250,300)
        else:
            idx = np.arange(len(y))
            valid = (offset+idx)%5==0
            idx = idx[~valid if split=='train' else valid]
        yield x,y,idx,subject
        offset += len(y)


@torch.inference_mode()
def cache(tower,name,split,device):
    dest = OUT/'tokens'/f'{name}_{split}.pt'
    if dest.exists():
        if name != 'MI_Weibo2014':
            return
        saved = torch.load(dest, weights_only=True)
        if sorted(set(saved['groups'])) == list(WEIBO_DEV):
            return
    dest.parent.mkdir(parents=True,exist_ok=True)
    tokens, labels, groups = [], [], []
    with h5py.File(DATA/f'{name}.h5') as f:
        for x,y,idx,group in blocks(f,name,split):
            for i in range(0,len(idx),64):
                rows = idx[i:i+64]
                # Only fetch the selected rows, including at speech partition boundaries.
                selection = slice(rows[0],rows[-1]+1) if rows[-1]-rows[0]+1==len(rows) else rows
                eeg=torch.from_numpy(x[selection]).to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    feat=tower(eeg)
                if not torch.isfinite(feat).all():
                    raise ValueError((name,group,i,'nonfinite tokens'))
                tokens.append(feat.half().cpu())
                labels.append(torch.from_numpy(y[selection].reshape(-1).astype('int64')))
            groups.extend([group]*len(idx))
    labels=torch.cat(labels)
    counts=labels.bincount().tolist()
    if len(counts)!=len(LABELS[name]) or min(counts)==0:
        raise ValueError((name,split,counts))
    tmp=dest.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(tokens=torch.cat(tokens),y=labels,groups=groups,tower=DIGEST),tmp)
    tmp.replace(dest)
    print(name,split,counts,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('datasets',nargs='+',choices=SOURCE+EXPERT+OOD)
    args=p.parse_args()
    if hashlib.sha256(CKPT.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('pretrain checkpoint digest mismatch')
    torch.set_num_threads(2)
    device=torch.device('cuda',args.gpu)
    tower=Tower(build_model_config(load_yaml()))
    tower.load_state_dict(torch.load(CKPT,map_location='cpu',weights_only=True),strict=True)
    tower.to(device).eval().requires_grad_(False)
    for ds in args.datasets:
        for split in (['val'] if ds in OOD else ['train','val']):
            cache(tower,ds,split,device)
