"""One final evaluation campaign over all released seeds and protocol states."""
import argparse
import json
from collections import Counter
import h5py
import torch

from data import DATA, CKPT, SOURCE, EXPERT, OOD, TRAIN_SUBS, WEIBO_DEV, WEIBO_FINAL, LABELS, ROOT
from LEAF import Tower
from load_config import build_model_config, load_yaml
from locked_run import LOCKED, verify, sha
from merge import Integration, METHODS
from spectrum import spectral_features
from train import contexts, build
from trajectory import TASKS, evaluate


def final_blocks(f,name):
    if 'testX' in f:
        yield f['testX'],f['testY'],0,'test'
        return
    subs = list(f)
    start = 0
    if name=='MI_Weibo2014':
        if tuple(subs)!=WEIBO_DEV+WEIBO_FINAL:
            raise ValueError('Weibo subjects changed')
        subs = WEIBO_FINAL
    elif name=='CS_BCIC_Speech':
        start = 300
    else:
        subs=subs[TRAIN_SUBS[name]:]
    for sub in subs:
        yield f[sub]['X'],f[sub]['Y'],start,sub


@torch.inference_mode()
def final_data(tower,name,device):
    features,ys,groups=[],[],[]
    with h5py.File(DATA/f'{name}.h5') as f:
        for x,y,start,sub in final_blocks(f,name):
            for i in range(start,len(y),64):
                eeg=torch.from_numpy(x[i:i+64]).to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    tok=tower(eeg)
                spec=spectral_features(eeg,256 if name=='CS_BCIC_Speech' else 200)
                features.append(torch.cat([tok.half(),spec.half()],1))
                ys.append(torch.as_tensor(y[i:i+64].reshape(-1).astype('int64'),device=device))
                groups.extend([sub]*len(eeg))
    labels=torch.cat(ys)
    assert len(labels.bincount())==len(LABELS[name]) and labels.bincount().min()>0
    return torch.cat(features),labels,groups,tok.shape[1]


def states(seed,device,ctx):
    root=LOCKED/f'seed{seed}'
    load=lambda a,r:torch.load(root/a/r/'best.pt',weights_only=True,map_location=device)
    base=load('spectrum','source')
    experts={d:load('spectrum',d) for d in EXPERT}
    yield 'spectrum/source', 'spectrum', base, {}
    yield 'qformer/source', 'qformer', load('qformer','source'), {}
    for role in ['joint12','joint11']:
        yield role,'spectrum',load('spectrum',role),{}
    for order,seq in [('main',EXPERT),('reverse',EXPERT[::-1])]:
        for method in METHODS:
            merger=Integration(base,ctx,method)
            for i,d in enumerate(seq,1):
                merger.add(d,experts[d])
                yield f'{order}/{method}/{i}', 'spectrum', merger.render(), merger.patches.copy()


def verify_seeds():
    required = {'qformer/source/best.pt'} | {f'spectrum/{d}/best.pt' for d in ['source',*EXPERT,'joint12','joint11']}
    for seed in range(3):
        root=LOCKED/f'seed{seed}'
        release=json.loads((root/'ready.json').read_text())
        if set(release)!=required or any(sha(root/name)!=digest for name,digest in release.items()):
            raise ValueError(('incomplete or changed release',seed))


@torch.inference_mode()
def main(device):
    verify()
    verify_seeds()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    folder=LOCKED/'official'
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        raise FileExistsError('Official campaign complete')
    tower=Tower(build_model_config(load_yaml()))
    tower.load_state_dict(torch.load(CKPT,weights_only=True,map_location='cpu'),strict=True)
    tower.to(device).eval()
    models={a:build(a).to(device).eval() for a in ('qformer','spectrum')}
    ctx=contexts(TASKS,device)
    # Hold released states once. Read each final EEG partition once, across all seeds.
    released=[list(states(seed,device,ctx)) for seed in range(3)]
    for d in TASKS:
        path=folder/f'{d}.json'
        if path.exists():
            continue
        x,y,groups,width=final_data(tower,d,device)
        result=dict(dataset=d,counts=y.bincount().tolist(),groups=dict(Counter(groups)),seeds={})
        for seed,variants in enumerate(released):
            scores={}
            for key,arch,shared,patches in variants:
                v=x[:,:width] if arch=='qformer' else x
                scores[key]=evaluate(models[arch],shared,patches,{d:(v,y)},ctx,groups)[d]
            result['seeds'][str(seed)]=scores
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result)+'\n')
        tmp.replace(path)
        print('scored',d,len(y),flush=True)
    (folder/'complete.json').write_text(json.dumps({d:sha(folder/f'{d}.json') for d in TASKS},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',required=True,type=int)
    main(torch.device('cuda',p.parse_args().gpu))
