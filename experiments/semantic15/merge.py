"""Data-free integration, exposed separately from the evaluator."""
import math
import torch
from torch.nn import functional as F

from data import SOURCE, EXPERT, LABELS
from train import anchors

CONTROLS = ('language','task_id','shuffle','manual')
METHODS = ('blockwise','patch',*CONTROLS)


def nbytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def root_pair(gram):
    val, vec = torch.linalg.eigh(gram)
    root = val.clamp_min(1e-7).sqrt()
    return (vec*root) @ vec.T, (vec/root) @ vec.T


def frames(tasks, ctx, mode, device):
    """Construct matched local probe keys and simulated relationship keys."""
    physical, visible = [], []
    vocab = sorted({label for d in SOURCE+EXPERT for label in LABELS[d]})
    generator = torch.Generator().manual_seed(880)
    orth = torch.linalg.qr(torch.randn(768,len(vocab),generator=generator))[0].T.to(device)
    for d in tasks:
        a = anchors(ctx[d])
        physical.append(a)
        root, inv = root_pair(a @ a.T)
        if mode == 'language':
            key = a
        elif mode == 'task_id':
            key = torch.zeros_like(a)
            start = 8*(SOURCE+EXPERT).index(d)
            key[:,start:start+len(a)] = root
        elif mode == 'shuffle':
            rng = torch.Generator().manual_seed(441+(SOURCE+EXPERT).index(d))
            order = torch.randperm(len(a),generator=rng)
            if (order==torch.arange(len(a))).all():
                order = order.roll(1)
            key = root @ (inv @ a)[order]
        elif mode == 'manual':
            rows = []
            for label in LABELS[d]:
                concepts = {'Positive':['Happy'],'Negative':['Sad','Fear','Disgust']}.get(label,[label])
                rows.append(F.normalize(orth[[vocab.index(c) for c in concepts]].sum(0),dim=0))
            raw = torch.stack(rows)
            key = root @ root_pair(raw @ raw.T)[1] @ raw
        else:
            raise ValueError(mode)
        visible.append(key)
    return torch.cat(physical),torch.cat(visible)


class Integration:
    def __init__(self,base,ctx,method,nontext='mean'):
        self.nontext = nontext
        self.base = base
        self.ctx = ctx
        self.method = method
        self.seen = []
        self.text_weights = {k for k,v in base.items() if v.ndim==2 and v.shape[1]==768}
        self.sums = {k:torch.zeros_like(v) for k,v in base.items()
                     if method!='patch' and (method not in CONTROLS or k not in self.text_weights)}
        self.local = {k:[] for k in self.text_weights}
        self.patches = {}

    def add(self,task,state):
        if task in self.seen:
            raise ValueError(task)
        self.seen.append(task)
        if self.method=='patch':
            self.patches[task]=state
            return
        for k,acc in self.sums.items():
            acc.add_(state[k]-self.base[k])
        if self.method in CONTROLS:
            a = anchors(self.ctx[task])
            for k in self.text_weights:
                self.local[k].append(a @ (state[k]-self.base[k]).T)

    def relation_frames(self,device):
        return frames(SOURCE+self.seen,self.ctx,self.method,device)

    def render(self):
        if not self.seen or self.method=='patch':
            return self.base
        n = len(self.seen)+1
        result = {}
        for k,acc in self.sums.items():
            weight = 1 if self.method=='arithmetic' else 1/n
            if self.method=='blockwise' and k in self.text_weights:
                weight = 1/math.sqrt(n)
            if self.nontext=='damped' and k not in self.text_weights:
                weight *= 0.5
            result[k]=self.base[k]+weight*acc
        if self.method in CONTROLS:
            keys,relation = self.relation_frames(next(iter(result.values())).device)
            gram = relation @ relation.T
            gram.diagonal().add_(0.1)
            count = sum(len(LABELS[t]) for t in SOURCE)
            for k,targets in self.local.items():
                zero = targets[0].new_zeros(count,targets[0].shape[1])
                coeff = torch.linalg.solve(gram,torch.cat([zero,*targets]))
                result[k]=self.base[k]+coeff.T @ keys
        return result

    def retained(self):
        return (nbytes(self.sums.values())+sum(nbytes(v) for v in self.local.values())
                +sum(nbytes(p.values()) for p in self.patches.values()))
