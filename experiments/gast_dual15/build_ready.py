"""Seal each seed as soon as its final development checkpoint is complete."""
import argparse
import time
import torch
from banks import build
from engine import TRACKS,dest,roles

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tracks',nargs='+',choices=TRACKS)
    args=p.parse_args()
    torch.set_num_threads(4)
    pending=[(t,s) for t in args.tracks for s in range(3)]
    while pending:
        for track,seed in pending.copy():
            if all(dest(track,seed,r).with_suffix('.json').exists() for r in roles(track)):
                build(track,seed)
                pending.remove((track,seed))
        if pending:
            time.sleep(5)
