"""Deterministic single-trial spectral tokens, indexed identically to frozen Tower tokens."""
import argparse
import os

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from data import DATA, OUT, SOURCE, EXPERT, OOD, blocks

BANDS = ((1,4), (4,8), (8,13), (13,20), (20,35), (35,80))
CHANNELS = 65
FEATURES = CHANNELS * (CHANNELS - 1) // 2 + CHANNELS
WORDS = (FEATURES + 255) // 256


def spectral_features(x, sample_rate):
    n = x.shape[-1]
    x = x - x.mean(-1, keepdim=True)
    fft = torch.fft.rfft(x * torch.hann_window(n,device=x.device))
    freq = torch.fft.rfftfreq(n, 1/sample_rate, device=x.device)
    rows, cols = torch.triu_indices(CHANNELS, CHANNELS, 1, device=x.device)
    bands = []
    for lo, hi in BANDS:
        part = fft[..., (freq >= lo) & (freq < hi)]
        cov = (part @ part.mH).real / (n * part.shape[-1])
        power = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)
        inv = power.rsqrt()
        corr = cov * inv.unsqueeze(-1) * inv.unsqueeze(-2)
        vec = torch.cat([power.log(), corr[:, rows, cols]], dim=-1)
        bands.append(F.pad(vec,(0,WORDS*256-FEATURES)))
    return torch.stack(bands,dim=1).reshape(len(x),len(BANDS)*WORDS,256)


def cache(name,split,device):
    folder = OUT/'spectrum'
    folder.mkdir(exist_ok=True)
    dest = folder/f'{name}_{split}.pt'
    if dest.exists():
        return
    tokens, labels, groups = [], [], []
    # The Speech builder pads the original 256-Hz trials directly.
    rate = 256 if name=='CS_BCIC_Speech' else 200
    with h5py.File(DATA/f'{name}.h5') as f:
        for x,y,idx,group in blocks(f,name,split):
            for i in range(0,len(idx),64):
                rows = idx[i:i+64]
                selection = slice(rows[0], rows[-1]+1) if rows[-1]-rows[0]+1 == len(rows) else rows
                feat = spectral_features(torch.from_numpy(x[selection]).to(device),rate)
                if not torch.isfinite(feat).all():
                    raise ValueError((name,group,i))
                tokens.append(feat.half().cpu())
                labels.extend(np.asarray(y[selection]).reshape(-1))
            groups.extend([group]*len(idx))
    base = torch.load(OUT/'tokens'/dest.name,weights_only=True)
    assert groups==base['groups'] and np.array_equal(labels,base['y'].numpy())
    tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(torch.cat(tokens),tmp)
    tmp.replace(dest)
    print(name,split,len(labels),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('datasets',choices=SOURCE+EXPERT+OOD,nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.datasets:
        for split in (['val'] if name in OOD else ['train','val']):
            cache(name,split,torch.device('cuda',args.gpu))
