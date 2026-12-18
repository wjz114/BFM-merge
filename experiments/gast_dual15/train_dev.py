"""Development-only fitting. No final split can be requested."""
import argparse
from engine import *

def train(track,device,seeds=range(3)):
    base=backbone(track).to(device).eval()
    diff=parity(track,base,device)
    dump(OUT/'fit'/track/'parity.json',dict(max_diff=diff))
    tasks=SOURCE+EXPERT+([CASE] if track=='leaf' else [])
    ctx=contexts(tasks,device)
    batches={}
    for d in tasks:
        for split in ('train','val'):
            batch=read_batch(base,track,d,split,device)
            # The two GPUs have 48 GB each. Reserve 12 GiB for training activations.
            needed=sum(v.numel()*v.element_size() for v in batch.values())
            if torch.cuda.mem_get_info()[0]-needed>12*1024**3:
                batch={k:(v.to(device) if k!='y' else v) for k,v in batch.items()}
            batches[d,split]=batch
        print(track,'prepared',d,flush=True)
    for seed in seeds:
        for role in roles(track):
            fit(track,seed,role,base,batches,ctx,device)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tracks',choices=TRACKS,nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,choices=range(3),default=list(range(3)))
    args=p.parse_args()
    device=device_setup()
    for track in args.tracks:
        train(track,device,args.seeds)
        torch.cuda.empty_cache()
