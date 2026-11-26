"""Cross-check scored populations against the registered trial identities."""
import json
import math
import numpy as np
from data import BLIND, CASE, EXPERT, HERE, LABELS, TASKS
from engine import MAIN, TRACKS
from evaluate_locked import wanted

def validate(split):
    identities=json.loads((HERE/'split_sha256.json').read_text())
    totals_by_domain={}
    for track in TRACKS:
        raw=json.loads((HERE/'results'/split/f'{track}.json').read_text())
        datasets=TASKS+([CASE] if track=='leaf' else []) if track in MAIN else EXPERT
        assert set(raw)==set(datasets)
        for d,seeds in raw.items():
            assert len(seeds)==3
            rows=sum(identities[d]['val' if split=='dev' else 'final']['groups'].values())
            native_size=len(LABELS[d])
            for variants in seeds:
                assert set(variants)==set(wanted(track,d))
                for scores in variants.values():
                    assert set(scores)==({'native','blind'} if d in BLIND else {'native'})
                    for mode,rec in scores.items():
                        cm=np.array(rec['confusion'])
                        dim=native_size if mode=='native' else 2
                        assert cm.shape==(dim,dim) and (cm>=0).all()
                        counts=cm.sum(axis=1)
                        assert (counts>0).all()
                        np.testing.assert_allclose(cm.diagonal()/counts,rec['recall'],atol=1e-7)
                        assert math.isclose(np.mean(rec['recall']),rec['bacc'],abs_tol=1e-7)
                        if mode=='native':
                            assert int(counts.sum())==rows
                        else:
                            orig=np.array(scores['native']['confusion']).sum(axis=1)
                            assert counts.tolist()==[orig[LABELS[d].index(k)] for k in ('Left','Right')]
                        prior=totals_by_domain.setdefault((d,mode),counts.tolist())
                        assert prior==counts.tolist()
    return sum(sum(v) for (d,m),v in totals_by_domain.items() if m=='native' and d!=CASE)
