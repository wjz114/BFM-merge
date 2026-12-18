"""Fixed unsupervised projections. No class labels enter sampling or fitting."""
import os
os.environ['NUMBA_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
import umap

HERE = Path(__file__).resolve().parent
OUT = HERE/'results/maps'
CODES = ['000','100','111','expert']


def umap2(z,metric):
    return umap.UMAP(n_neighbors=30,min_dist=.25,n_components=2,random_state=42,
                     n_jobs=1,metric=metric).fit_transform(z)


def project(track, kind):
    path = OUT / f'{track}_{kind}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    target = OUT/f'{track}_{kind}_projection.npz'
    if target.exists():
        cached = np.load(target)
        if str(cached['sha'])==digest and str(cached['script'])==hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            return
    data = np.load(path,allow_pickle=False)
    if kind=='atlas':
        tasks = json.loads((OUT/f'{track}_checks.json').read_text())['tasks']
        z = np.concatenate([np.concatenate([data[f'{d}_{s}'] for s in range(3)],1) for d in tasks])
        assert len(z)==2400 and np.isfinite(z).all()
        xy = umap2(z,'cosine')
        extra = dict(tasks=tasks)
    else:
        # For each EEG trial concatenate the class-centered logits of the three training replicates.
        idx = np.random.default_rng(42).choice(len(data['y']),size=1800,replace=False)
        z = np.array([[data[f'{c}_{s}'][idx] for s in range(3)] for c in CODES])
        z = (z-z.mean(axis=-1,keepdims=True)).transpose(0,2,1,3).reshape(-1,9)
        xy = umap2(z,'euclidean').reshape(len(CODES),-1,2)
        extra = dict(idx=idx)
    np.savez(target, xy=xy, sha=digest, script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **extra)
    print(track, kind,xy.shape,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tracks',nargs='+')
    args = parser.parse_args()
    for t in args.tracks:
        for kind in ['emotion','atlas']:
            if (OUT/f'{t}_{kind}.npz').exists():
                project(t,kind)
