"""Paired seed-0 comparisons on the same held-out development trials."""
import argparse
import json

import numpy as np
import torch

from data import EXPERT, OUT, SOURCE


def paired_gain(y, before, after, groups):
    """Resample subjects jointly, or stratified trials for anonymous folds."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    delta = (after.argmax(1).numpy() == y).astype(float) - (before.argmax(1).numpy() == y)
    rng = np.random.default_rng(1401)
    classes = np.unique(y)
    observed = np.mean([delta[y == label].mean() for label in classes])
    subjects = np.unique(groups)
    if len(subjects) > 1:
        count = np.array([[np.sum((groups == s) & (y == c)) for c in classes] for s in subjects])
        gain = np.array([[delta[(groups == s) & (y == c)].sum() for c in classes] for s in subjects])
        draws = rng.multinomial(len(subjects), np.ones(len(subjects))/len(subjects), size=5000)
        denom = draws @ count
        valid = (denom > 0).all(axis=1)
        sample = ((draws[valid] @ gain) / denom[valid]).mean(axis=1)
        unit = 'subject'
    else:
        sample = np.zeros(5000)
        for c in classes:
            values, counts = np.unique(delta[y == c], return_counts=True)
            draws = rng.multinomial(counts.sum(), counts/counts.sum(), size=len(sample))
            sample += draws @ values / counts.sum() / len(classes)
        unit = 'trial (stratified)'
    return dict(gain=observed, ci95=np.quantile(sample,[0.025,0.975]).tolist(), unit=unit,
                subjects=len(subjects) if unit == 'subject' else None, trials=len(y))


def best(path):
    return max(json.loads(path.read_text()), key=lambda row:row['macro'])


def audit(arch):
    root = OUT/'seed0'
    source = best(root/arch/'source/development.json')
    baseline = best(root/'qformer/source/development.json')
    result = dict(candidate=arch, source=source, baseline=baseline, experts={})
    for d in EXPERT:
        folder = root/arch/d
        data = torch.load(OUT/'tokens'/f'{d}_val.pt', weights_only=True)
        def logits(filename):
            return torch.load(folder/filename, weights_only=True)[d]
        groups = data['groups']
        if d == 'EMO_SEED_3_seg4':
            # Builder concatenates subjects, each with validation trial IDs 9..11.
            y = data['y'].numpy()
            starts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1]
            if not np.array_equal(y[starts], np.tile([2,1,0],15)):
                raise ValueError('Unexpected SEED-3 validation trial order')
            groups = np.repeat(np.arange(15), np.diff(np.r_[starts[::3],len(y)]))
        entry = paired_gain(data['y'], logits('source_logits.pt'), logits('val_logits.pt'), groups)
        entry['before'] = json.loads((folder/'before.json').read_text())[d]['bacc']
        entry['after'] = best(folder/'development.json')['macro']
        result['experts'][d] = entry
    result['pass'] = bool(source['macro'] >= baseline['macro'] and
                          all(row['ci95'][0] > 0 for row in result['experts'].values()))
    (root/arch/'gate1.json').write_text(json.dumps(result, indent=2)+'\n')
    for d, row in result['experts'].items():
        print(d, *(round(100*v,2) for v in (row['before'],row['after'],*row['ci95'])))
    print('Source macro, baseline, pass',source['macro'],baseline['macro'],result['pass'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arch')
    audit(parser.parse_args().arch)
