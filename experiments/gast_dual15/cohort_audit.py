"""Subject-set checks supplement row hashes for flat preconstructed partitions."""
import ast
import hashlib
import json
from data import HERE, ROOT, TASKS, dump
from splits import REF, original

def flat_subjects(tree,d):
    names={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            key=node.targets[0].id
            if key in ('SUBJECTS','ADHD_SUBJECTS','Control_SUBJECTS') and isinstance(node.value,ast.List):
                names[key]=ast.literal_eval(node.value)
    return (names['ADHD_SUBJECTS'][40:]+names['Control_SUBJECTS'][40:]
            if d=='ADHD_AliMotie' else names['SUBJECTS'])

def audit_cohorts():
    rows=json.loads((HERE/'split_sha256.json').read_text())
    result={}
    for d in TASKS:
        groups=list(rows[d]['final']['groups'])
        if groups==['test']:
            rel='leaf_datasets/'+d.removesuffix('_seg4')+'.py'
            old=original(REF/rel)
            source=ROOT/rel
            assert source.read_bytes()==(REF/rel).read_bytes()
            subjects=flat_subjects(ast.parse(source.read_bytes()),d)
            assert subjects==flat_subjects(old,d)
            origin='preprocessing subject list at 469f953'
        else:
            subjects=groups
            origin='HDF5 final subject groups verified against semantic15 official.blocks'
        assert len(set(subjects))==len(subjects)
        result[d]=dict(count=len(subjects),origin=origin,
                       sha256=hashlib.sha256(json.dumps(subjects,separators=(',',':')).encode()).hexdigest())
    dump(HERE/'cohort_sha256.json',result)

if __name__=='__main__':
    audit_cohorts()
