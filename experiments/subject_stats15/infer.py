"""Read-only locked inference supplement with subject-specific confusion matrices."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / "gast_dual15"
STRENGTH = HERE.parent / "icml_strengthen15"
sys.path[:0] = [str(STRENGTH), str(DUAL)]
from pipeline import make_backbone, make_model, cb_mid, forward_mid10, spectral_features, inputs, contexts, device_setup
from data import DATA, SOURCE, EXPERT, LABELS, get_blocks, row_sha, sha, dump
from integration import METHODS
from reve_top import reve_mid20
from routers import ROUTER_MODES, prompt_router_index, select_logits_from_bank

TASKS = SOURCE + EXPERT
SPLITS = json.loads((DUAL/"split_sha256.json").read_text())
MAPPING = json.loads((HERE/"subject_map.json").read_text())
RESULTS = HERE/"results"
TRACKS = ("leaf", "cb", "reve")

def verified_bank(base, tr, seed):
    release_path = base/("release.json" if base==DUAL else "release_strengthen.json")
    files = json.loads(release_path.read_text())["files"]
    p=base/"outputs/banks"/tr/f"seed{seed}.pt"
    receipt=p.with_suffix(".json")
    assert sha(receipt)==files[str(receipt.relative_to(base))]
    digest=sha(p)
    assert digest==files[str(p.relative_to(base))]==json.loads(receipt.read_text())["bank_sha256"]
    return torch.load(p,weights_only=True,mmap=True,map_location="cpu")

def verify_manifest():
    for base in (DUAL, STRENGTH):
        rel=json.loads((base/("release.json" if base==DUAL else "release_strengthen.json")).read_text())["files"]
        for name,val in rel.items():
            p=base/name
            if p.suffix in (".py",".yaml") or p.name in ("split_sha256.json","cohort_sha256.json"):
                assert sha(p)==val,("locked file changed",str(p))
    for d in TASKS:
        assert MAPPING[d]["split_sha256"]==SPLITS[d]["final"]["sha256"]

@torch.no_grad()
def read_batch(base,track,d,device):
    manifest=SPLITS[d]["final"]
    total=sum(manifest["groups"].values())
    buf={}
    offset=0
    base=base.to(device).eval()
    with h5py.File(DATA/f"{d}.h5","r") as f:
        blocks=list(get_blocks(f,d,"final"))
        assert row_sha(blocks)==manifest,(d,"split mismatch")
        for x,y,rows,_ in blocks:
            bs=48 if track=="reve" and x.shape[-1]>1000 else 64
            for begin in range(0,len(rows),bs):
                idx=rows[begin:begin+bs]
                sl=slice(idx[0],idx[-1]+1)
                eeg=torch.from_numpy(x[sl][idx-idx[0]]).to(device).float()
                target=torch.from_numpy(y[sl].reshape(-1)[idx-idx[0]].astype("int64"))
                tensors={"y":target}
                if track=="reve":
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        tensors["x"]=reve_mid20(base,eeg).half().cpu()
                elif track=="cb":
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        tensors["x"]=cb_mid(base,eeg).half().cpu()
                else:
                    tensors["x"]=forward_mid10(base,eeg).half().cpu()
                    tensors["spec"]=spectral_features(eeg,200).half().cpu()
                for key,item in tensors.items():
                    if key not in buf:
                        buf[key]=torch.empty((total,*item.shape[1:]),dtype=item.dtype)
                    buf[key][offset:offset+len(idx)].copy_(item)
                offset+=len(idx)
    assert offset==total==MAPPING[d]["rows"]
    assert buf["y"].unique().tolist()==list(range(len(LABELS[d])))
    for row in MAPPING[d]["subjects"]:
        yy=buf["y"][row["start"]:row["stop"]].numpy()
        assert {str(k):int(v) for k,v in zip(*np.unique(yy,return_counts=True))}==row["label_counts"],(d,row)
    return buf

def compose_banks(tr,seed):
    extended=verified_bank(STRENGTH,tr,seed)
    if tr=="reve":return extended
    main=verified_bank(DUAL,tr,seed)
    # Both banks use content-addressed tensor IDs and identical roles.
    for role in ("source",*EXPERT):
        assert main["variants"][role]==extended["variants"][role],(tr,seed,role)
    return {part:{**main[part],**extended[part]} for part in ("arrays","states","variants")}

def locked_records(tr):
    ext=json.loads((STRENGTH/"results/final"/f"{tr}.json").read_text())
    if tr=="reve":return ext
    main=json.loads((DUAL/"results/final"/f"{tr}.json").read_text())
    return {d:[{**main[d][s],**ext[d][s]} for s in range(3)] for d in TASKS}

def subject_confusions(logits,y,subs):
    C=logits.shape[1]
    pred=logits.argmax(1)
    return torch.bincount(subs*C*C+y*C+pred,minlength=int(subs.max()+1)*C*C).reshape(-1,C,C).cpu().numpy()

@torch.inference_mode()
def infer_seed(model,bank,batch,d,ctx,device,locked,endpoint_only=False):
    # All role logits are required for endpoint router rules, but only the expert's
    # own task was originally evaluated in the single-model table.
    roles=["source",*EXPERT,"joint10"]
    variants=[*roles,*[f"{m}/{k}" for m in (*METHODS,"gast_cov") for k in ([5] if endpoint_only else range(1,6))]]
    groups={}
    aliases={}
    for name in variants:
        ident=bank["variants"][name]
        aliases[name]=ident
        ref=bank["states"][ident]
        prefix=tuple(sorted((k,v) for k,v in ref.items() if not k.startswith("head.")))
        groups.setdefault(prefix,{})[ident]=ref
    batch_dev={k:v.to(device) for k,v in batch.items()}
    y=batch_dev["y"]
    subs=torch.empty_like(y)
    for i,row in enumerate(MAPPING[d]["subjects"]):
        subs[row["start"]:row["stop"]]=i
    nat={}
    per_id={}
    role_ids={aliases[r] for r in roles}
    prompt=ctx[d]
    for prefix,refs in groups.items():
        model.restore({k:bank["arrays"][v] for k,v in prefix})
        feats=torch.cat([model.representations(inputs(batch_dev,slice(i,i+96),device)) for i in range(0,len(y),96)],dim=0)
        for ident,ref in refs.items():
            model.restore({k:bank["arrays"][v] for k,v in ref.items() if k.startswith("head.")})
            logits=torch.cat([model.head(c,prompt) for c in feats.split(256)],dim=0)
            per_id[ident]=subject_confusions(logits,y,subs)
            if ident in role_ids: nat[ident]=logits
        del feats
    out={name:per_id[ident] for name,ident in aliases.items() if name in locked}
    stack=torch.stack([nat[aliases[r]] for r in roles[:-1]],dim=0)
    idx=prompt_router_index(prompt,[list(SOURCE),*([e] for e in EXPERT)],ctx)
    for m in ROUTER_MODES:
        out[m]=subject_confusions(select_logits_from_bank(stack,m,prompt_idx=idx),y,subs)
    # The additional synthetic Oracle is defined from source / specialist rows later.
    diffs={}
    for name,cm in out.items():
        old=np.asarray(locked[name]["native"]["confusion"])
        new=cm.sum(axis=0)
        assert cm.shape[0]==len(MAPPING[d]["subjects"]) and np.array_equal(new.sum(1),old.sum(1)),(d,name)
        if not np.array_equal(new,old):
            bacc=lambda a: np.mean(a.diagonal()/a.sum(1))
            diffs[name]={"l1_confusion":int(np.abs(new-old).sum()),"bacc_pp_delta":100*float(bacc(new)-bacc(old))}
    return {name:cm.tolist() for name,cm in out.items()},diffs

def run(track,endpoint_only=False):
    verify_manifest()
    device=device_setup()
    outdir=RESULTS/("endpoint" if endpoint_only else "full")/track
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=locked_records(track)
        banks=[compose_banks(track,s) for s in range(3)]
        base=make_backbone(track)
        model=make_model(track,base,0).to(device).eval()
        ctx=contexts(TASKS,device)
        for d in TASKS:
            path=outdir/f"{d}.json"
            if path.exists():
                print(track,d,"already complete",flush=True)
                continue
            start=time.monotonic()
            batch=read_batch(base,track,d,device)
            seeds=[]; mismatch=[]
            for s,b in enumerate(banks):
                result,diffs=infer_seed(model,b,batch,d,ctx,device,old[d][s],endpoint_only)
                seeds.append(result); mismatch.append(diffs)
                print(track,d,"seed",s,"variants",len(result),"mismatches",len(diffs),flush=True)
            dump(path,dict(track=track,dataset=d,subjects=[r["subject"] for r in MAPPING[d]["subjects"]],split_sha256=SPLITS[d]["final"]["sha256"],seeds=seeds,mismatches=mismatch))
            print(track,d,"completed",round(time.monotonic()-start,1),"s",flush=True)
            del batch
            torch.cuda.empty_cache()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("track",choices=TRACKS)
    p.add_argument("--endpoint-only",action="store_true")
    args=p.parse_args()
    run(args.track,args.endpoint_only)
