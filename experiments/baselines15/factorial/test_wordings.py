"""Post hoc EEG validation of original and alternative task instructions, locked stage 5."""
import argparse
import os
import json
import torch
import numpy as np
from torch.nn import functional as F
from run import HERE, p, infer, make_cells, load, tensor_digest, iso, read_final
from head import family, load_instructions, ROOT, anchors
from probe_language import instructions, OUT


@torch.inference_mode()
def evaluate(track, device):
    infer.verify_manifest()
    folder = HERE/'results'/track
    sealed = json.loads((folder/'manifest.json').read_text())
    torch.set_num_threads(2 if track == 'reve' else 4)
    banks = []
    ctx = p.contexts(infer.TASKS,'cpu')
    for seed in range(3):
        base, experts = load(track, seed)
        cells = make_cells(track, seed)
        bank = {k:cells[k] for k in ('011','111')}
        for k,state in bank.items():
            assert {n:tensor_digest(v) for n,v in state.items()} == sealed['banks'][seed][k]
        bank['shuffled'] = iso.merge('leaf' if track=='leaf' else 'cb',base,experts,ctx,'gast_shuffle')
        assert all(torch.equal(st[k],bank['111'][k]) for st in bank.values()
                   for k in st if not k.startswith('head.'))
        banks.append(bank)
    torch.set_num_threads(2)
    ref = (p.HERE if track=='reve' else p.DUAL)/'results/final'/f'{track}.json'
    original = json.loads(ref.read_text())
    root = ROOT/'text_embeddings'
    text = dict(zip((root/'mpnet-base.txt').read_text().splitlines(),np.load(root/'mpnet-base.npy'),strict=True))
    prompts = {d:[] for d in p.EXPERT}
    for d, i, phrase, a in instructions(ctx):
        q = (F.normalize(torch.tensor(text[phrase]).float(),dim=0),ctx[d][1])
        torch.testing.assert_close(anchors(q),a)
        if i==0:
            torch.testing.assert_close(ctx[d][0],q[0])
            q = ctx[d]
        prompts[d].append((phrase,tuple(x.to(device) for x in q)))
    base = p.make_backbone(track).to(device).eval()
    model = p.make_model(track,base,0).to(device).eval()
    result = []
    for d in p.EXPERT:
        record = json.loads((folder/f'{d}.json').read_text())
        assert record['seal']==p.sha(folder/'manifest.json')
        batch = read_final(base,track,d,device)
        y = batch['y'].to(device)
        for s,bank in enumerate(banks):
            model.restore(bank['111'])
            feat = torch.cat([model.representations(p.inputs(batch,slice(i,i+96),device)).cpu()
                              for i in range(0,len(y),96)])
            for method,st in bank.items():
                model.restore({k:v for k,v in st.items() if k.startswith('head.')})
                refrow = (original[d][s]['gast_shuffle/5'] if method=='shuffled'
                          else record['seeds'][s][method])
                for i,(phrase,q) in enumerate(prompts[d]):
                    z = torch.cat([model.head(x.to(device),q) for x in feat.split(256)])
                    assert z.isfinite().all()
                    metrics = p.metrics(z,y)
                    if i == 0:
                        assert metrics['confusion']==refrow['native']['confusion']
                    result.append(dict(track=track,seed=s,dataset=d,prompt_id=i,instruction=phrase,
                                       method=method,confusion=metrics['confusion'],bacc_pct=100*metrics['bacc']))
        print(track,d,len(prompts[d]),'instructions, all reference checks passed',flush=True)
        del batch,feat
    p.dump(OUT/f'{track}_wordings.json',dict(results=result,factorial=p.sha(folder/'manifest.json'),
                                             script=p.sha(HERE/'test_wordings.py'),reference=p.sha(ref)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tracks',nargs='+',choices=['leaf','cb','reve'])
    parser.add_argument('--gpu',required=True,choices=['0','1','2'])
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    device=p.device_setup()
    for track in args.tracks:
        evaluate(track,device)
