"""Probe class-conditioned weight responses to all archived instruction wordings."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from run import HERE, infer, p, load, make_cells, tensor_digest, anchors, iso, map_blocks
from head import family, load_instructions, ROOT

OUT = HERE / 'results/maps'
NAMES = ['leaf','cb','reve']


def instructions(ctx):
    bank = ROOT / 'text_embeddings'
    emb = dict(zip((bank/'mpnet-base.txt').read_text().splitlines(),
                   np.load(bank/'mpnet-base.npy'), strict=True))
    words = load_instructions()
    for d in p.EXPERT:
        for i, prompt in enumerate(words[family(d)]):
            a = anchors((F.normalize(torch.tensor(emb[prompt]).float(), dim=0),ctx[d][1]))
            if i == 0:
                torch.testing.assert_close(a,anchors(ctx[d]))
            yield d,i,prompt,a


@torch.inference_mode()
def probe(track, seed):
    torch.set_num_threads(2 if track=='reve' else 4)
    ctx = p.contexts(infer.TASKS,'cpu')
    base, experts = load(track,seed)
    sealed = json.loads((HERE/'results'/track/'manifest.json').read_text())
    cells = make_cells(track,seed)
    keys = sorted(k for k,w in base.items() if k.startswith('head.') and w.ndim==2 and w.shape[1]==768)
    for code in ['011','111']:
        assert {k:tensor_digest(w) for k,w in cells[code].items()} == sealed['banks'][seed][code]
    assert all(torch.equal(cells['011'][k],cells['111'][k]) for k in base if k not in keys)
    models = {code:cells[code] for code in ['011','111']}
    arch = 'leaf' if track=='leaf' else 'cb'
    models['shuffled'] = iso.merge(arch,base,experts,ctx,'gast_shuffle')
    target = {d:{k:v[k] for k in keys} for d,v in experts.items()}
    source = torch.cat([anchors(ctx[t]) for t in p.SOURCE])
    for key,_,_,_,direct,blocks in iso.geometries(arch,base,source):
        if direct:
            for d,exp in experts.items():
                tr = iso.transport(cells['111'][key],exp[key])
                target[d][direct] = map_blocks(exp[direct],tr,blocks)
    def vector(st,a):
        return torch.cat([a.double() @ (st[k].double()-base[k].double()).T for k in keys],1)
    def metrics(y,z):
        n = y.norm(dim=1)
        assert n.min()>0
        x = (y*z).sum(1)/n.square()
        b = (z-x[:,None]*y).norm(dim=1)/n
        e = (z-y).norm(dim=1)/n
        torch.testing.assert_close((x-1).square()+b.square(),e.square())
        return torch.stack([x,b,e,F.cosine_similarity(y,z)],1).numpy()
    rows = []
    bank = {}
    for d,i,prompt,a in instructions(ctx):
        truth = vector(target[d],a)
        bank[f'{d}_{i}_target'] = truth.numpy()
        for method,state in models.items():
            response = vector(state,a)
            bank[f'{d}_{i}_{method}'] = response.numpy()
            for name, values in zip(p.LABELS[d],metrics(truth,response)):
                rows.append([track,seed,d,name,i,prompt,method,*values])
    print(track,seed,keys,len(rows),flush=True)
    np.savez(OUT/f'{track}_{seed}_language.npz',**bank)
    return rows


if __name__=='__main__':
    infer.verify_manifest()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for track in NAMES:
        for s in range(3):
            rows.extend(probe(track,s))
    with (OUT/'language.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['track','seed','dataset','label','prompt_id','instruction','method',
                    'parallel','orthogonal','relative_error','cosine'])
        w.writerows(rows)
