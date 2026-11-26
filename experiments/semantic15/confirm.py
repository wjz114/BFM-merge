import argparse
import torch
from data import OUT, EXPERT
from experiment import development, TASKS, METHODS
from freeze import verify
from prepare import sha, dump
from train import run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=[0,1,2])
    p.add_argument('gpu',type=int)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    dec=verify()
    arch=dec['arch']
    device=torch.device('cuda',a.gpu)
    dst=OUT/f'seed{a.seed}'/arch
    for role in ['source',*EXPERT,'joint10']:
        if a.seed>0 and (arch=='calibrated' or role=='joint10'):
            run(arch,a.seed,device,role)
    development(arch,a.seed,device,dec['nontext'],METHODS,TASKS,dst/'development_all.json')
    dump(dst/'ready.json',{r:sha(dst/r/'best.pt') for r in ['source',*EXPERT,'joint10']})
    print('ready',a.seed,flush=True)
