"""One-shot post-lock scoring of the main experiment only."""
import argparse
import json
from collections import Counter
import h5py
import numpy as np
import torch

from data import DATA, CKPT, OUT, EXPERT, LABELS, WEIBO_DEV, WEIBO_FINAL, TRAIN_SUBS, Tower, build_model_config, load_yaml
from experiment import TASKS, METHODS, variants
from evaluate import evaluate
from train import contexts,build
from spectrum import spectral_features
from prepare import dump, sha
from freeze import verify


def blocks(f,name):
    if 'testX' in f:
        yield f['testX'],f['testY'],'test'
        return
    subjects=list(f)
    if name=='MI_Weibo2014':
        assert tuple(subjects)==WEIBO_DEV+WEIBO_FINAL
        subjects=WEIBO_FINAL
    else:
        subjects=subjects[TRAIN_SUBS[name]:]
    for sub in subjects:
        yield f[sub]['X'],f[sub]['Y'],sub


@torch.inference_mode()
def final_data(tower,name,device,binary_hg=True):
    from load_datasets import filter_classes
    features,labels,groups=[],[],[]
    with h5py.File(DATA/f'{name}.h5') as f:
        for x,y,group in blocks(f,name):
            all_y=y[:].reshape(-1)
            idx=np.arange(len(y))
            if binary_hg and name=='MI_HighGamma':
                idx,_=filter_classes(name,idx,all_y)
            for i in range(0,len(idx),64):
                rows=idx[i:i+64]
                sl=slice(rows[0],rows[-1]+1) if rows[-1]-rows[0]+1==len(rows) else rows
                eeg=torch.from_numpy(x[sl]).to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    tok=tower(eeg)
                features.append(torch.cat([tok.half(),spectral_features(eeg,200).half()],1))
                labels.extend(all_y[sl])
                groups.extend([group]*len(rows))
    y=torch.tensor(labels,device=device,dtype=torch.long)
    assert y.unique().tolist()==list(range(len(LABELS[name]) if binary_hg else 3))
    return torch.cat(features),y,groups


def released():
    dec=verify()
    for seed in range(3):
        root=OUT/f'seed{seed}'/dec['arch']
        m=json.loads((root/'ready.json').read_text())
        assert set(m)=={'source',*EXPERT,'joint10'}
        assert all(sha(root/d/'best.pt')==v for d,v in m.items())
    return dec


def tower_for(device):
    tower=Tower(build_model_config(load_yaml()))
    tower.load_state_dict(torch.load(CKPT,weights_only=True,map_location='cpu'))
    return tower.to(device).eval()


@torch.inference_mode()
def main(device):
    dec=released()
    arch=dec['arch']
    dest=OUT/'official'
    if (dest/'complete.json').exists():
        raise FileExistsError('Main official campaign already completed')
    ctx=contexts(TASKS,device)
    released_states=[list(variants(arch,s,device,ctx,dec['nontext'],METHODS)) for s in range(3)]
    model=build(arch).to(device).eval()
    tower=tower_for(device)
    for d in TASKS:
        path=dest/f'{d}.json'
        if path.exists():
            continue
        x,y,g=final_data(tower,d,device)
        results={}
        for seed,states in enumerate(released_states):
            results[seed]={k:evaluate(model,w,p,{d:(x,y)},ctx,g)[d] for k,w,p,_ in states}
        dump(path,dict(seeds=results,counts=y.bincount().tolist(),groups=dict(Counter(g))))
        print('scored',d,len(y),flush=True)
    dump(dest/'complete.json',{d:sha(dest/f'{d}.json') for d in TASKS})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    main(torch.device('cuda',p.parse_args().gpu))
