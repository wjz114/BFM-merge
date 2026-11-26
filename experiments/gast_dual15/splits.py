"""Independent replay of the committed reference selectors. Reads no EEG values."""
import argparse
import ast
import json
import subprocess
from data import *

REF = ROOT.parent / 'clean-semantic-15'

def original(path):
    rel = str(path.relative_to(REF))
    blob = subprocess.check_output(['git','-C',str(REF),'show','469f953:'+rel])
    if blob != path.read_bytes():
        raise ValueError(f'Reference drift: {rel}')
    return ast.parse(blob)

def function(path, name, namespace):
    tree = original(path)
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]), str(path),'exec'),namespace)
    return namespace[name]

def reference_selectors():
    from load_datasets import filter_classes
    original(REF/'load_datasets.py')
    sources={}
    for epoch in ('semantic15','semantic16'):
        path=REF/'experiments'/epoch/'data.py'
        tree=original(path)
        ns=dict(np=np)
        for node in tree.body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('TRAIN_SUBS','WEIBO_DEV','WEIBO_FINAL','OOD'):
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        sources[epoch]=ns
    final=function(REF/'experiments/semantic15/official.py','blocks',sources['semantic15'])
    dev=function(REF/'experiments/semantic16/data.py','blocks',sources['semantic16'])
    # prepare.hg has its own binary-before-subsampling rule.
    hg=original(REF/'experiments/semantic15/prepare.py')
    assert any(isinstance(n,ast.FunctionDef) and n.name=='hg' for n in hg.body)
    def select(f,name,split):
        ds='MI_HighGamma' if name==CASE else name
        if split=='final':
            for x,y,g in final(f,ds):
                rows=np.arange(len(y))
                if name=='MI_HighGamma':
                    rows,_=filter_classes(ds,rows,y[:].reshape(-1))
                yield x,y,rows,g
        elif name=='MI_HighGamma':
            offset=0
            for g in list(f)[:10]:
                x,y=f[g]['X'],f[g]['Y']
                keep,_=filter_classes(ds,np.arange(len(y)),y[:].reshape(-1))
                yield x,y,keep[(offset+np.arange(len(keep)))%5==0],g
                offset+=len(keep)
        else:
            yield from dev(f,ds,split)
    return select

def audit():
    ref=reference_selectors()
    manifest={}
    for name in TASKS+[CASE]:
        ds='MI_HighGamma' if name==CASE else name
        with h5py.File(DATA/f'{ds}.h5') as f:
            manifest[name]={}
            for split in parts(name):
                expected=row_sha(ref(f,name,split))
                actual=row_sha(get_blocks(f,name,split))
                if actual != expected:
                    raise ValueError((name,split,actual,expected))
                manifest[name][split]=actual
    path=HERE/'split_sha256.json'
    if path.exists() and manifest!=json.loads(path.read_text()):
        raise ValueError('Split digest changed')
    dump(path,manifest)
    print(f'Verified {len(manifest)-1} datasets + case, {sum(map(len,manifest.values()))} split digests')

if __name__=='__main__':
    audit()
