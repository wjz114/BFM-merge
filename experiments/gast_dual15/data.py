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
EXPERT = ['MI_BCIC_IV2a','MI_BCIC_Upperlimb','EMO_SEED_3_seg4','Workload','ADHD_AliMotie']
OOD = ['MI_HighGamma','MI_PhysioNet','MI_ShanghaiU','MI_Shin2017A','MI_Weibo2014']
LABELS = {k:v for k,v in load_targets().items() if k in SOURCE+EXPERT+OOD}
LABELS.update(MI_HighGamma=['Left','Right'],MI_Weibo2014=['Left','Right'],MI_ShanghaiU=['Left','Right'])
TRAIN_SUBS = dict(MI_OpenBMI=42,MI_Cho2017=40,SSVEP_OpenBMI=42,MI_HighGamma=10,MI_BCIC_IV2a=7,
                  MI_BCIC_Upperlimb=11,Workload=32,MI_PhysioNet=80,MI_ShanghaiU=20,MI_Shin2017A=22)


WEIBO_DEV = ('S01','S02','S03','S04','S05')
WEIBO_FINAL = ('S06','S07','S08','S09','S10')


TASKS = SOURCE + EXPERT + OOD
CASE = 'HighGamma3'
IV = 'MI_BCIC_IV2a'
LABELS[CASE] = ['Left','Right','Foot']
BLIND = [SOURCE[0], SOURCE[1], IV, *OOD]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def dump(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def dev_blocks(f, name, split):
    from load_datasets import filter_classes
    if name not in TASKS+[CASE] or split not in ('train','val') or (split=='train' and name in OOD):
        raise ValueError((name,split))
    if 'trainX' in f:
        prefix = 'train' if split=='train' else 'valid'
        yield f[prefix+'X'],f[prefix+'Y'],np.arange(len(f[prefix+'Y'])),prefix
        return
    subjects=list(f)
    if name=='MI_Weibo2014':
        assert tuple(subjects)==WEIBO_DEV+WEIBO_FINAL
        subjects=WEIBO_DEV
    else:
        subjects=subjects[:TRAIN_SUBS['MI_HighGamma' if name==CASE else name]]
    offset=0
    for subject in subjects:
        x,y=f[subject]['X'], f[subject]['Y']
        rows=np.arange(len(y))
        if name=='MI_HighGamma':
            rows,_=filter_classes(name,rows,y[:].reshape(-1))
        if name!='MI_Weibo2014':
            val=(offset+np.arange(len(rows)))%5==0
            offset+=len(rows)
            rows=rows[val if split=='val' else ~val]
        yield x,y,rows,subject

def final_blocks(f, name):
    dataset = 'MI_HighGamma' if name == CASE else name
    if 'testX' in f:
        yield f['testX'], f['testY'], np.arange(len(f['testY'])), 'test'
        return
    subjects = WEIBO_FINAL if name == 'MI_Weibo2014' else list(f)[TRAIN_SUBS[dataset]:]
    for subject in subjects:
        x, y = f[subject]['X'], f[subject]['Y']
        rows = np.arange(len(y))
        if name == 'MI_HighGamma':
            rows = rows[y[:].reshape(-1) != 2]
        yield x, y, rows, subject

def row_sha(blocks):
    digest = hashlib.sha256()
    groups = {}
    for x, y, rows, group in blocks:
        assert len(x) == len(y)
        groups[group] = len(rows)
        digest.update((group+'\n').encode())
        digest.update(np.asarray(rows, dtype='<i8').tobytes())
    return dict(sha256=digest.hexdigest(), groups=groups)

def parts(name):
    return ['val', 'final'] if name in OOD else ['train', 'val', 'final']

def get_blocks(f, name, split):
    return final_blocks(f, name) if split == 'final' else dev_blocks(f, name, split)
