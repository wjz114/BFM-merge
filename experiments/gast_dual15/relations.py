"""Data-free integration, exposed separately from the evaluator."""
import math
import torch
from torch.nn import functional as F

from data import SOURCE, EXPERT, LABELS
from head import anchors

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


