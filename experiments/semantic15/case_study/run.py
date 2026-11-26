"""Independent three-class execution-to-imagery diagnosis after the main lock."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from data import HERE,OUT,OLD,SOURCE
from train import read,build,contexts,anchors,metrics
from prepare import sha,dump
from merge import Integration,frames,root_pair
from experiment import weights
from official import final_data,tower_for
from evaluate import evaluate

CASE=HERE/'case_study'
RESULT=CASE/'outputs'
HG='MI_HighGamma'
IV='MI_BCIC_IV2a'


def case_context(device):
    ctx=contexts(SOURCE+[IV],device)
    instr,labels=ctx[IV]
    ctx[HG]=(instr,labels[:3])
    return ctx


def native(split,device):
    locked=json.loads((OLD/'locked_files.json').read_text())
    paths=[OLD/f'outputs/{kind}/{HG}_{split}.pt' for kind in ('tokens','spectrum')]
    for p in paths:
        assert sha(p)==locked[str(p.relative_to(OLD))]
    t=torch.load(paths[0],weights_only=True)
    s=torch.load(paths[1],weights_only=True)
    assert t['y'].unique().tolist()==[0,1,2]
    return torch.cat([t['tokens'],s],1).to(device),t['y'].to(device)


def train_hg(seed,arch,device):
    model=build(arch).to(device)
    model.load_state_dict(weights(arch,seed,'source',device))
    ctx=case_context(device)[HG]
    train,y=native('train',device)
    xval,yval=native('val',device)
    rng=np.random.default_rng(seed)
    pools=[np.flatnonzero(y.cpu().numpy()==i) for i in range(3)]
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    dest=RESULT/f'seed{seed}'
    dest.mkdir(exist_ok=True,parents=True)
    best=-1
    trace=[]
    for step in range(1,385):
        model.train()
        ids=np.concatenate([rng.choice(pool,16) for pool in pools])
        rng.shuffle(ids)
        pred=model(train[ids].float(),ctx)
        loss=F.binary_cross_entropy_with_logits(pred,F.one_hot(y[ids],3).float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (96,192,384):
            model.eval()
            with torch.inference_mode():
                score=metrics(torch.cat([model(v.float(),ctx) for v in xval.split(256)]),yval)['bacc']
            trace.append([step,score])
            if score>best:
                best=score
                torch.save(model.state_dict(),dest/'hg3.pt')
    dump(dest/'fit.json',dict(trace=trace,sha256=sha(dest/'hg3.pt')))


class Physiology(Integration):
    def relation_frames(self,device):
        keys,relation=super().relation_frames(device)
        if HG not in self.seen:
            return keys,relation
        desc=torch.from_numpy(np.load(CASE/'descriptors.npy')).to(device)
        start=0
        for d in SOURCE+self.seen:
            prompt,labels=self.ctx[d]
            end=start+len(labels)
            if d in (IV,HG):
                labels=labels.clone()
                labels[2]=desc[0 if d==HG else 1]
                modified=anchors((prompt,labels))
                root,_=root_pair(keys[start:end]@keys[start:end].T)
                _,inv=root_pair(modified@modified.T)
                relation[start:end]=root@inv@modified
            start=end
        return keys,relation


@torch.inference_mode()
def evaluate_case(split,arch,mode,device):
    path=RESULT/f'{split}.json'
    if path.exists():
        raise FileExistsError(path)
    if split=='final':
        assert (OUT/'official/complete.json').is_file()
        tower=tower_for(device)
        batches={d:final_data(tower,d,device,binary_hg=(d!=HG))[:2] for d in [HG,IV]}
    else:
        batches={HG:native('val',device),IV:read(IV,'val',device)}
    ctx=case_context(device)
    rows={}
    for seed in range(3):
        base=weights(arch,seed,'source',device)
        iv=weights(arch,seed,IV,device)
        f=RESULT/f'seed{seed}/hg3.pt'
        assert sha(f)==json.loads(f.with_name('fit.json').read_text())['sha256']
        hg=torch.load(f,weights_only=True,map_location=device)
        model=build(arch).to(device).eval()
        def eval_state(w):
            return evaluate(model,w,{},batches,ctx,[])
        row={}
        for label,cls in [('generic',Integration),('explicit',Physiology)]:
            a=cls(base,ctx,'language',mode)
            a.add(IV,iv)
            if label=='generic':
                row['before']=eval_state(a.render())
            a.add(HG,hg)
            row[label]=eval_state(a.render())
        rows[seed]=row
    dump(path,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fit','dev','final'])
    p.add_argument('gpu',type=int)
    a=p.parse_args()
    assert (HERE/'LOCK.md').is_file()
    assert sha(Path(__file__)) in (CASE/'LOCK.md').read_text()
    assert sha(CASE/'descriptors.npy') in (CASE/'LOCK.md').read_text()
    settings=json.loads((HERE/'development_decision.json').read_text())
    device=torch.device('cuda',a.gpu)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    if a.action=='fit':
        for seed in range(3):
            torch.manual_seed(seed)
            train_hg(seed,settings['arch'],device)
    else:
        evaluate_case(a.action,settings['arch'],settings['nontext'],device)
