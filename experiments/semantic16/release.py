"""Materialize the three locked unified heads and verify their predictions on development."""
import argparse
import json
from pathlib import Path

import torch
from data import CKPT, DIGEST, EXPERT, LABELS, OUT
from locked_run import LOCKED, sha, verify
from merge import Integration
from official import verify_seeds, states
from train import build, contexts, read
from trajectory import evaluate, TASKS


@torch.inference_mode()
def export(device):
    verify()
    verify_seeds()
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(2)
    ctx = contexts(TASKS,device)
    batches = {d:read(d,'val',device,'spectrum') for d in TASKS}
    groups = torch.load(OUT/'tokens/MI_Weibo2014_val.pt',weights_only=True)['groups']
    folder = LOCKED/'release'
    folder.mkdir(exist_ok=True)
    manifest = dict(architecture='spectrum',method='language',tower=str(CKPT),
                    tower_sha256=DIGEST,order=EXPERT,labels=LABELS,seeds={})
    for seed in range(3):
        root = LOCKED/f'seed{seed}'/'spectrum'
        # Materialize the exact state builder and order used by the locked final evaluator.
        shared = next(shared for key,_,shared,_ in states(seed,device,ctx) if key=='main/language/7')
        path = folder/f'seed{seed}_language.pt'
        torch.save({k:v.cpu() for k,v in shared.items()},path)
        saved = torch.load(path,map_location=device,weights_only=True)
        if set(shared)!=set(saved) or any(not torch.equal(v,saved[k]) for k,v in shared.items()):
            raise ValueError(f'Deployed weights differ after serialization for seed {seed}')
        model = build('spectrum').to(device).eval()
        live = evaluate(model,shared,{},batches,ctx,groups)
        restored = evaluate(model,saved,{},batches,ctx,groups)
        if restored != live:
            raise ValueError(f'Deployed predictions changed on serialization for seed {seed}')
        expected = json.loads((root/'trajectory/main/language.json').read_text())[-1]['tasks']
        replay = {}
        for name in TASKS:
            current = torch.tensor(restored[name]['confusion'])
            prior = torch.tensor(expected[name]['confusion'])
            replay[name] = dict(confusion_l1=(current-prior).abs().sum().item(),
                                delta_bacc=restored[name]['bacc']-expected[name]['bacc'])
        print(seed,'largest BAcc difference from archived development',max(abs(v['delta_bacc']) for v in replay.values()),flush=True)
        manifest['seeds'][seed] = dict(head=path.name,sha256=sha(path),
                                      source=f'../seed{seed}/spectrum/source/best.pt',
                                      source_sha256=sha(root/'source/best.pt'),development_replay=replay)
    (folder/'release.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Validated bitwise weight round trips and all 16 development readouts for each release.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    export(torch.device('cuda',p.parse_args().gpu))
