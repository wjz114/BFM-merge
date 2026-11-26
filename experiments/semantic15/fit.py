import argparse
import torch
from data import EXPERT
from train import run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arch',choices=['base','calibrated'])
    p.add_argument('seed',type=int)
    p.add_argument('gpu',type=int)
    p.add_argument('roles',nargs='+',choices=['joint10','source','experts'])
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    for role in a.roles:
        for d in (EXPERT if role=='experts' else [role]):
            run(a.arch,a.seed,torch.device('cuda',a.gpu),d)
