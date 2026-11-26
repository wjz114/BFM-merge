import numpy as np
import torch

from data import OUT, SOURCE, EXPERT, OOD, LABELS, CKPT
from train import build, contexts, metrics, read


TASKS = SOURCE + EXPERT + OOD


def emotion_scores(logits,y,name):
    labels = LABELS[name]
    neg = [i for i,k in enumerate(labels) if k in ('Sad','Fear','Disgust')]
    neutral = labels.index('Neutral')
    happy = labels.index('Happy')
    grouped = torch.stack([logits[:,neg].logsumexp(1),logits[:,neutral],logits[:,happy]],1)
    broad = torch.zeros(len(labels),device=y.device,dtype=torch.long)
    broad[neutral],broad[happy] = 1,2
    subset = broad[y]==0
    inverse = torch.tensor(neg,device=y.device)
    neg_y = (y[subset,None]==inverse).long().argmax(1)
    return dict(coarse=metrics(grouped,broad[y]),negative=metrics(logits[subset][:,neg],neg_y))


@torch.inference_mode()
def evaluate(model,shared,patches,batches,ctx,weibo_groups):
    result = {}
    for d,(x,y) in batches.items():
        model.load_state_dict(patches.get(d,shared))
        logits = torch.cat([model(v.float(),ctx[d]) for v in x.split(192)])
        if not torch.isfinite(logits).all():
            raise ValueError(('nonfinite scores',d))
        entry = metrics(logits,y)
        entry['mean_logit'] = logits.mean(0).tolist()
        entry['binary_nll'] = torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.nn.functional.one_hot(y,logits.shape[1]).float()).item()
        entry['prediction_share'] = (logits.argmax(1).bincount(minlength=logits.shape[1])/len(y)).tolist()
        if d in ('EMO_SEED_4_seg4','EMO_SEED_5_seg4'):
            entry.update(emotion_scores(logits,y,d))
        if d=='MI_Weibo2014':
            entry['subject_bacc']={}
            for group in sorted(set(weibo_groups)):
                mask = torch.tensor(np.asarray(weibo_groups)==group,device=y.device)
                entry['subject_bacc'][group] = metrics(logits[mask],y[mask])['bacc']
        result[d]=entry
    return result


