"""Materialize the primary single head and verify byte parity across Gate 3 controls."""
import json
from pathlib import Path
import torch
from data import OUT,SOURCE,EXPERT
from experiment import weights,TASKS
from merge import CONTROLS,Integration,nbytes
from train import contexts
from official import released
from prepare import sha,dump

if __name__=='__main__':
    dec=released()
    device=torch.device('cuda',0)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    target=OUT/'release'
    target.mkdir(exist_ok=True)
    with torch.inference_mode():
        ctx=contexts(TASKS,device)
        manifest={}
        for seed in range(3):
            arch=dec['arch']
            base=weights(arch,seed,'source',device)
            sizes={}
            for method in CONTROLS:
                merger=Integration(base,ctx,method,dec['nontext'])
                for d in EXPERT: merger.add(d,weights(arch,seed,d,device))
                state=merger.render()
                sizes[method]=nbytes(state.values())
                if method=='language':
                    path=target/f'seed{seed}.pt'
                    torch.save({k:v.cpu() for k,v in state.items()},path)
                    restored=torch.load(path,weights_only=True,map_location=device)
                    assert all(torch.equal(v,restored[k]) for k,v in state.items())
            assert len(set(sizes.values()))==1
            manifest[seed]=dict(head=path.name,sha256=sha(path),head_bytes=sizes)
        dump(target/'release.json',manifest)
        print(manifest)
