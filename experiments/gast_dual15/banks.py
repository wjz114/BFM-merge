"""Seal all deployable states on development weights, including equality checks."""
import hashlib
import json
import torch
from engine import MAIN, DEPTH, TRACKS, Model, backbone, dest, roles
from data import CASE, HERE, EXPERT, OUT, SOURCE, TASKS, dump, sha
from head import contexts
from integration import CASE_METHODS, METHODS, merge

def nbytes(state):
    return sum(w.numel()*w.element_size() for w in state.values())

def tensor_digest(w):
    return hashlib.sha256(w.detach().contiguous().numpy().tobytes()).hexdigest()

def store_state(state,arrays,refs):
    ref={}
    for key,value in state.items():
        digest=tensor_digest(value)
        arrays.setdefault(digest,value)
        ref[key]=digest
    h=hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest()
    refs[h]=ref
    return h

def location(track,seed):
    return OUT/'banks'/track/f'seed{seed}.pt'

def storage(track,source,ctx):
    base=backbone(track)
    model=Model(track,base,0)
    if track=='cb':
        prefix={k:v for k,v in base.state_dict().items() if k.startswith('patch_embedding.') or
                (k.startswith('encoder.layers.') and int(k.split('.')[2])<10)}
    else:
        prefix={k:v for k,v in base.state_dict().items() if
                k.startswith(('tokenizer.','mask_inProj.','next_inProj.')) or k=='pos_embedding' or
                ('_transformer.layers.' in k and int(k.split('.')[2])<10)}
    # TopTowerLoRA already owns the inference causal mask and both terminal norms.
    state={**model.top.state_dict(),**{'head.'+k:v for k,v in model.head.state_dict().items()}}
    # Shared dictionary of unique physical prompt/label vectors.
    embeddings={tensor_digest(row):row for d in TASKS for row in (ctx[d][0],*ctx[d][1])}
    return nbytes(prefix)+nbytes(state)+nbytes(embeddings),nbytes(source)

def build(track,seed):
    path=location(track,seed)
    receipt=path.with_suffix('.json')
    if receipt.exists():
        assert sha(path)==json.loads(receipt.read_text())['bank_sha256']
        return
    tasks=TASKS+([CASE] if track=='leaf' else [])
    ctx=contexts(tasks,'cpu')
    trained={}
    input_hashes={}
    for role in roles(track):
        p=dest(track,seed,role)
        rec=json.loads(p.with_suffix('.json').read_text())
        input_hashes[role]=sha(p)
        assert input_hashes[role]==rec['sha256']
        trained[role]=torch.load(p,map_location='cpu',weights_only=True)
    source=trained['source']
    model_bytes,patch_bytes=storage(track,source,ctx)
    arrays,states,variants,order={},{},{},{}
    def register(label,state):
        variants[label]=store_state(state,arrays,states)
    for role,state in trained.items():
        register(role,state)
    methods=METHODS if track in MAIN else ['gast_mean']
    for k in (range(1,6) if track in MAIN else [5]):
        experts={d:trained[d] for d in EXPERT[:k]}
        for method in methods:
            label=f'{method}/{k}'
            state=merge(track,source,experts,ctx,method)
            if set(state)!=set(source) or not all(w.isfinite().all() for w in state.values()):
                raise ValueError((track,seed,label))
            register(label,state)
            if k==5:
                rev=merge(track,source,dict(reversed(experts.items())),ctx,method)
                delta=max(float((state[key]-rev[key]).abs().max()) for key in state)
                order[method]=delta
                if delta!=0:
                    raise ValueError((label,'permutation difference',delta))
    if track=='leaf':
        experts={d:trained[d] for d in (EXPERT[0],CASE)}
        for method in CASE_METHODS:
            register('case/'+method,merge(track,source,experts,ctx,method))
    record=dict(states=states,variants=variants,order=order,model_bytes=model_bytes,
                patch_bytes=patch_bytes,input_hashes=input_hashes)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(dict(arrays=arrays,**record),tmp)
    tmp.replace(path)
    dump(receipt,dict(bank_sha256=sha(path),**{k:record[k] for k in ('variants','order','model_bytes','patch_bytes','input_hashes')}))
    print(track,seed,'sealed states',len(states),path.stat().st_size,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('track',choices=TRACKS)
    p.add_argument('seed',type=int,choices=range(3))
    args=p.parse_args()
    torch.set_num_threads(4)
    build(args.track,args.seed)
