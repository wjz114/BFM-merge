"""Freeze source, selected epochs, all folded variants and the complete dev evaluation."""
import json
import os
import subprocess
import sys
from pathlib import Path
from data import CASE, CKPT, HERE, OUT, ROOT, TASKS, dump, sha
from banks import location
from cb_top import CBRAMOD_CKPT, CBRAMOD_REPO
from engine import TRACKS, dest, roles
from splits import audit

LOCK=HERE/'release.json'

def files():
    names=[*HERE.glob('*.py'),HERE/'PROTOCOL.md', HERE/'split_sha256.json',HERE/'cohort_sha256.json',
           ROOT/'LEAF.py',ROOT/'load_config.py',ROOT/'load_datasets.py',
           ROOT/'configs/tasks.yaml',ROOT/'configs/LEAF_mpnet.yaml',ROOT/'configs/env.yaml',
           ROOT/'text_embeddings/mpnet-base.npy',ROOT/'text_embeddings/mpnet-base.txt',
           HERE.parent/'semantic15/case_study/descriptors.npy',ROOT/'tests/test_gast_dual15.py',
           CBRAMOD_REPO/'models/cbramod.py',CBRAMOD_REPO/'models/criss_cross_transformer.py',
           CKPT,CBRAMOD_CKPT]
    for track in TRACKS:
        names.extend([HERE/'results/dev'/f'{track}.json',OUT/'fit'/track/'parity.json'])
        for seed in range(3):
            bank=location(track,seed)
            names.extend([bank,bank.with_suffix('.json')])
            for role in roles(track):
                p=dest(track,seed,role)
                names.extend([p,p.with_suffix('.json')])
    return {os.path.relpath(p,HERE):sha(p) for p in sorted(names)}

def verify_release():
    locked=subprocess.check_output(['git','show','HEAD:'+str(LOCK.relative_to(ROOT))],cwd=ROOT)
    if locked!=LOCK.read_bytes():
        raise RuntimeError('Commit the exact release manifest before final access')
    record=json.loads(locked)
    if files()!=record['files']:
        raise RuntimeError('Released inputs differ')
    return sha(LOCK)

def freeze():
    if LOCK.exists():
        verify_release()
        return
    audit()
    from cohort_audit import audit_cohorts
    audit_cohorts()
    subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(ROOT/'tests'),
                    '-p','test_gast_dual15.py'],check=True,env={**os.environ,'OMP_NUM_THREADS':'2'})
    from report import summarize
    # Exercise the complete report against development-only JSON before opening final.
    summarize('dev')
    for track in TRACKS:
        assert json.loads((OUT/'fit'/track/'parity.json').read_text())['max_diff']<1e-4
        for seed in range(3):
            rec=json.loads(location(track,seed).with_suffix('.json').read_text())
            assert all(x==0 for x in rec['order'].values())
            assert rec['bank_sha256']==sha(location(track,seed))
            for role in roles(track):
                p=dest(track,seed,role)
                assert rec['input_hashes'][role]==sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tracked=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True)
    if tracked.strip():
        raise ValueError('Commit confirmation code before release')
    dump(LOCK,dict(commit=code,files=files()))

if __name__=='__main__':
    freeze()
