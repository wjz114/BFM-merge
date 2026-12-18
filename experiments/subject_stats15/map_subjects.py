"""Recover subject boundaries from sealed group manifests and original preprocessing metadata.
Reads only labels/metadata, not EEG arrays. Reconstructs full ordered test label sequences.
"""
import ast
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.io import whosmat

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / "gast_dual15"
ROOT = HERE.parents[1]
DATA = Path("/home/jingzhou/data/LEAF/Downstream")
RAW = Path("/media/eeg")
SOURCE = ["MI_OpenBMI","MI_Cho2017","EMO_SEED_4_seg4","EMO_SEED_5_seg4","SSVEP_OpenBMI"]
ARRIVALS = ["MI_BCIC_IV2a","MI_BCIC_Upperlimb","EMO_SEED_3_seg4","Workload","ADHD_AliMotie"]
TASKS = SOURCE + ARRIVALS
SPLITS = json.loads((DUAL/"split_sha256.json").read_text())
COHORT = json.loads((DUAL/"cohort_sha256.json").read_text())

def literals(file):
    out = {}
    for node in ast.parse(file.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return out

def eeg_shapes(path):
    info = {int(k.split("_eeg")[-1]): (k,shape) for k,shape,_ in whosmat(path) if "_eeg" in k}
    assert len(info) in (15,24), (path, info.keys())
    assert all(shape[0] == 62 for _,shape in info.values())
    return {trial:shape[1] for trial,(_,shape) in info.items()}

def flat_labels(d):
    stem = d.removesuffix("_seg4")
    cfg = literals(ROOT/"leaf_datasets"/(stem+".py"))
    raw = RAW/stem
    rec = {}
    if d=="EMO_SEED_3_seg4":
        for sub in cfg["SUBJECTS"]:
            files = sorted((raw/"eeg_raw_data").glob(sub+"_*.mat"))
            assert len(files)==3
            lengths = [eeg_shapes(f) for f in files]
            rec[sub]=np.concatenate([np.full(sum(x[i] for x in lengths)//800,cfg["RAW_TRIAL_LABELS"][i-1]+1) for i in range(13,16)])
    elif d=="EMO_SEED_4_seg4":
        for sub in cfg["SUBJECTS"]:
            segments=[]
            for session in (1,2,3):
                files = list((raw/"eeg_raw_data"/str(session)).glob(sub+"_*.mat"))
                assert len(files)==1
                lengths=eeg_shapes(files[0])
                segments.extend(np.full(lengths[i]//800,cfg["RAW_TRIAL_LABELS"][session][i-1]) for i in range(21,25))
            rec[sub]=np.concatenate(segments)
    elif d=="EMO_SEED_5_seg4":
        labels = []
        for s in (1,2,3):
            for i in range(10,15):
                length=cfg["time_stamp"][s]["end"][i]-cfg["time_stamp"][s]["start"][i]
                labels.append(np.full(length//4,cfg["session_labels"][s][i]))
        for sub in cfg["SUBJECTS"]:
            assert all(len(list((raw/"EEG_raw").glob(f"{sub}_{s}*.cnt")))==1 for s in (1,2,3))
            rec[sub]=np.concatenate(labels)
    elif d=="ADHD_AliMotie":
        for key,label,folder in [("ADHD_SUBJECTS",1,"ADHD_Diagnosed"),("Control_SUBJECTS",0,"ADHD_Control")]:
            for sub in cfg[key][40:]:
                shape={k:v for k,v,_ in whosmat(raw/folder/(sub+".mat"))}[sub]
                assert shape[1]==19
                rec[sub]=np.full(round(shape[0]*200/128)//2000,label)
    else:
        raise ValueError(d)
    return rec

def digest_subjects(ids):
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()

def main():
    manifest = {}
    for d in TASKS:
        groups = SPLITS[d]["final"]["groups"]
        with h5py.File(DATA/f"{d}.h5","r") as f:
            if list(groups)==["test"]:
                rec=flat_labels(d)
                expected=np.concatenate(list(rec.values()))
                y=np.asarray(f["testY"]).reshape(-1)
                assert len(expected)==len(y)==groups["test"],(d,len(expected),len(y),groups)
                assert np.array_equal(expected,y),(d,np.flatnonzero(expected!=y)[:20])
                method="preprocessor order + original MAT shape metadata/timestamps + full test label verification"
            else:
                rec={k:np.asarray(f[k]["Y"]).reshape(-1) for k in groups}
                assert {k:len(v) for k,v in rec.items()}==groups
                method="sealed HDF5 subject groups"
            ids=list(rec)
            assert len(ids)==COHORT[d]["count"] and digest_subjects(ids)==COHORT[d]["sha256"],d
            boundaries=[]
            offset=0
            for sub,y in rec.items():
                assert len(y)>0
                boundaries.append(dict(subject=sub,start=offset,stop=offset+len(y),label_counts={str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))}))
                offset+=len(y)
            manifest[d]=dict(method=method,rows=offset,subjects=boundaries,split_sha256=SPLITS[d]["final"]["sha256"],cohort_sha256=COHORT[d]["sha256"])
        print(d,len(boundaries),offset,method,flush=True)
    (HERE/"subject_map.json").write_text(json.dumps(manifest,indent=2)+"\n")

if __name__=="__main__":
    main()
