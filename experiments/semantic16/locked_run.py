"""Reproduce one seed after verifying the development lock."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from data import OUT, HERE, EXPERT, ROOT, CKPT, DIGEST, DATA
from merge import METHODS
from train import run
from trajectory import run as trajectories

LOCKED = OUT/'locked'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify():
    manifest = HERE/'locked_files.json'
    if sha(manifest) not in (HERE/'LOCK.md').read_text():
        raise ValueError('Lock manifest differs')
    for name,digest in json.loads(manifest.read_text()).items():
        if sha(HERE/name) != digest:
            raise ValueError(f'Locked input differs: {name}')
    for name,entry in json.loads((HERE/'data_files.json').read_text()).items():
        stat = (DATA/f'{name}.h5').stat()
        if (stat.st_size,stat.st_mtime_ns) != (entry['bytes'],entry['mtime_ns']):
            raise ValueError(f'Raw data file changed: {name}')
    if sha(CKPT) != DIGEST:
        raise ValueError('Unexpected Tower')


def train_seed(seed,device):
    verify()
    dest = LOCKED/f'seed{seed}'
    if (dest/'ready.json').exists():
        raise FileExistsError(dest/'ready.json')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    roles = [('qformer','source')]+[('spectrum',d) for d in ['source',*EXPERT,'joint12','joint11']]
    for arch,role in roles:
        run(arch,seed,device,role,LOCKED)
    trajectories(seed,device,METHODS,['main','reverse'],LOCKED)
    weights = {str(p.relative_to(dest)):sha(p) for p in dest.glob('*/*/best.pt')}
    if len(weights)!=len(roles):
        raise ValueError('Missing release model')
    (dest/'ready.json').write_text(json.dumps(weights,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--seed',type=int,required=True,choices=[0,1,2])
    args=p.parse_args()
    train_seed(args.seed,torch.device('cuda',args.gpu))
