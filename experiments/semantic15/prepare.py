"""Verify only authorized reference inputs and rebuild binary HighGamma development rows."""
import argparse
import hashlib
import json
import shutil

import h5py
import numpy as np
import torch

from data import HERE, ROOT, DATA, CKPT, DIGEST, OLD, OUT, SOURCE, EXPERT, OOD, Tower, build_model_config, load_yaml
from spectrum import spectral_features


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def prepare():
    old_hash=json.loads((OLD/'locked_files.json').read_text())
    checked={}
    for name in ('train.py','locked_run.py','../../text_embeddings/mpnet-base.npy','../../text_embeddings/mpnet-base.txt'):
        if sha(OLD/name)!=old_hash[name]:
            raise ValueError(name)
    assert sha(CKPT)==DIGEST
    for d in SOURCE+EXPERT+OOD:
        if d=='MI_HighGamma':
            continue
        for split in (['val'] if d in OOD else ['train','val']):
            for kind in ('tokens','spectrum'):
                name=f'outputs/{kind}/{d}_{split}.pt'
                digest=sha(OLD/name)
                if digest!=old_hash[name]:
                    raise ValueError(name)
                checked[name]=digest
    for seed in range(3):
        root=OLD/'outputs/locked'/f'seed{seed}'
        manifest=json.loads((root/'ready.json').read_text())
        for role in ['source',*EXPERT]:
            key=f'spectrum/{role}/best.pt'
            src=root/key
            digest=sha(src)
            if digest!=manifest[key]:
                raise ValueError(src)
            dst=OUT/f'seed{seed}/base'/role
            dst.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst/'best.pt')
            assert sha(dst/'best.pt')==digest
            checked[f'seed{seed}/{role}']=digest
    dump(HERE/'shared_inputs.json',checked)


@torch.inference_mode()
def hg(device):
    from load_datasets import filter_classes
    tower=Tower(build_model_config(load_yaml()))
    assert sha(CKPT)==DIGEST
    tower.load_state_dict(torch.load(CKPT,weights_only=True,map_location='cpu'))
    tower.to(device).eval()
    tokens,spec,ys,groups=[],[],[],[]
    offset=0
    with h5py.File(DATA/'MI_HighGamma.h5') as f:
        for sub in list(f)[:10]:
            y=f[sub]['Y'][:].reshape(-1)
            keep,_=filter_classes('MI_HighGamma',np.arange(len(y)),y)
            rows=keep[(offset+np.arange(len(keep)))%5==0]
            offset+=len(keep)
            for i in range(0,len(rows),64):
                idx=rows[i:i+64]
                eeg=torch.from_numpy(f[sub]['X'][idx]).to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    tokens.append(tower(eeg).half().cpu())
                spec.append(spectral_features(eeg,200).half().cpu())
                ys.extend(y[idx])
                groups.extend([sub]*len(idx))
    y=torch.tensor(ys,dtype=torch.long)
    assert y.unique().tolist()==[0,1]
    for kind,item in [('tokens',dict(tokens=torch.cat(tokens),y=y,groups=groups,tower=DIGEST)),('spectrum',torch.cat(spec))]:
        p=OUT/kind/'MI_HighGamma_val.pt'
        p.parent.mkdir(parents=True,exist_ok=True)
        torch.save(item,p)
    print('HighGamma development',len(y),y.bincount().tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--hg',action='store_true')
    a=p.parse_args()
    if a.hg:
        hg(torch.device('cuda',0))
    else:
        prepare()
