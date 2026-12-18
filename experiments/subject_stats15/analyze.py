"""Paired whole-participant inference of native BAcc, fixed dataset weights, no seed pseudoreplication."""
import argparse
import csv
import json
import itertools
import statistics
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
MAPPING=json.loads((HERE/"subject_map.json").read_text())
SOURCE=list(MAPPING)[:5]
ARRIVAL=list(MAPPING)[5:]
TASKS=SOURCE+ARRIVAL
TRACKS=("leaf","cb","reve")
MERGERS=("arithmetic","ties","dare_ties","tsv_global","blockwise","naive","no_transport","gast_mean","gast_tsv","gast_cov","gast_task_id","gast_shuffle","gast_manual")
ROUTERS=("ensemble_6x","router_max_prob","router_max_margin","router_min_entropy","router_prompt_sim")
REFS=("source","oracle_patch","joint10",*ROUTERS)
METHODS=(*MERGERS,*REFS)
METRICS=("ten","auc","retention","plasticity","fwt","bwt")
RANDOM_DRAWS=100_000
BOOT_DRAWS=10_000

def holm(rows,field="p",target="p_holm"):
    ordered=sorted((i for i,r in enumerate(rows) if r[field] is not None),key=lambda i:rows[i][field])
    prev=0.
    for rank,i in enumerate(ordered):
        prev=max(prev,min(1.,(len(ordered)-rank)*rows[i][field]))
        rows[i][target]=prev

def load(track):
    root=HERE/"results/full"/track
    out={}; discrepancies=[]
    for d in TASKS:
        f=root/f"{d}.json"
        r=json.loads(f.read_text())
        assert r["subjects"]==[x["subject"] for x in MAPPING[d]["subjects"]]
        assert r["split_sha256"]==MAPPING[d]["split_sha256"]
        assert len(r["seeds"])==3
        keys=r["seeds"][0].keys()
        assert all(data.keys()==keys for data in r["seeds"])
        out[d]={k:np.mean([a[k] for a in r["seeds"]],axis=0) for k in keys}
        for s,ds in enumerate(r["mismatches"]):
            discrepancies.extend(dict(track=track,dataset=d,seed=s,variant=m,**v) for m,v in ds.items())
    return out,discrepancies

def score(raw,method,d,k):
    if method=="oracle_patch":
        key=d if d in ARRIVAL[:k] else "source"
    elif method in ("source","joint10",*ROUTERS):
        key=method
    else:
        key=f"{method}/{k}" if k else "source"
    return raw[d][key]

def terms(metric):
    r=[]
    if metric=="ten":
        r=[(d,5,1/10) for d in TASKS]
    elif metric=="auc":
        r=[(d,k,(.1 if k in (0,5) else .2)/10) for k in range(6) for d in TASKS]
    elif metric=="retention":
        r=[(d,k,1/25) for k in range(1,6) for d in SOURCE]
    elif metric=="plasticity":
        r=[(d,k,1/5) for k,d in enumerate(ARRIVAL,1)]
    elif metric=="fwt":
        r=[(d,k,1/4/(5-k)) for k in range(1,5) for d in ARRIVAL[k:]]
        # The common Source0 reference cancels in paired method differences.
    elif metric=="bwt":
        for k in range(2,6):
            for j,d in enumerate(ARRIVAL[:k-1],1):
                w=1/4/(k-1)
                r.extend([(d,k,w),(d,j,-w)])
    return r

def numerator(raw,a,b,metric):
    n={}
    den={}
    for d,k,w in terms(metric):
        ca=score(raw,a,d,k); cb=score(raw,b,d,k)
        tot=np.rint(ca.sum(axis=2))
        assert np.allclose(tot,ca.sum(axis=2),atol=1e-9,rtol=0) and np.allclose(tot,cb.sum(axis=2),atol=1e-9,rtol=0)
        dif=(np.diagonal(ca,axis1=1,axis2=2)-np.diagonal(cb,axis1=1,axis2=2))*w
        if d not in n:
            n[d]=dif.copy();den[d]=tot
        else:
            assert np.array_equal(tot,den[d])
            n[d]+=dif
    return n,den

def cluster_id(d,subject,sensitivity):
    if d in ("MI_OpenBMI","SSVEP_OpenBMI"):
        return ("OpenBMI",subject)
    if sensitivity and d.startswith("EMO_SEED_"):
        return ("SEED-ordinal-sensitivity",subject)
    return (d,subject)

class Resampling:
    def __init__(self,sensitivity=False):
        self.sensitivity=sensitivity
        self.cluster_map={}
        next_id=0
        membership=defaultdict(list)
        adhd={}
        for d,v in MAPPING.items():
            ids=[]
            for row in v["subjects"]:
                key=cluster_id(d,row["subject"],sensitivity)
                if key not in self.cluster_map:
                    self.cluster_map[key]=next_id;next_id+=1
                index=self.cluster_map[key]
                membership[index].append(d)
                if d=="ADHD_AliMotie":adhd[index]=next(iter(row["label_counts"]))
                ids.append(index)
            setattr(self,"_"+d,np.array(ids))
        self.n=next_id
        self.ids={d:getattr(self,"_"+d) for d in TASKS}
        # Draw clusters jointly in strata with identical task membership.
        strata=defaultdict(list)
        for j,ds in membership.items():strata[(tuple(ds),adhd.get(j))].append(j)
        rng=np.random.default_rng(20261201+int(sensitivity))
        self.signs=rng.integers(0,2,size=(RANDOM_DRAWS,self.n),dtype=np.int8).astype(np.float32)*2-1
        W=np.zeros((BOOT_DRAWS,self.n),dtype=np.float64)
        for ix in strata.values():
            W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=BOOT_DRAWS)
        self.boot={d:W[:,ix] for d,ix in self.ids.items()}

    def analyze(self,n,den):
        contrib=np.zeros(self.n)
        boot=np.zeros(BOOT_DRAWS)
        for d,num in n.items():
            tot=den[d]
            assert (tot.sum(0)>0).all()
            v=(num/tot.sum(0)).mean(1)*100
            np.add.at(contrib,self.ids[d],v)
            w=self.boot[d]
            bootstrap_tot=w@tot
            assert (bootstrap_tot>0).all(),d
            boot+=100*((w@num)/bootstrap_tot).mean(1)
        effect=contrib.sum()
        test=self.signs@contrib.astype(np.float32)
        # Float32 matmul tolerance makes equality inclusive.
        p=(1+np.count_nonzero(np.abs(test)>=abs(effect)-1e-5))/(len(test)+1)
        ci=np.quantile(boot,[.025,.975])
        return dict(delta_pp=float(effect),ci_low=float(ci[0]),ci_high=float(ci[1]),p=float(p),n_clusters=int(len(set(np.concatenate([self.ids[d] for d in n])))))

class WithinTask:
    def __init__(self,d):
        rows=MAPPING[d]["subjects"]; self.n=len(rows)
        rng=np.random.default_rng(24680+TASKS.index(d))
        if self.n<=16:
            v=np.arange(1<<self.n,dtype=np.uint32)
            self.signs=((v[:,None]>>np.arange(self.n,dtype=np.uint32))&1).astype(float)*2-1
            self.exact=True
        else:
            self.signs=rng.integers(0,2,size=(RANDOM_DRAWS,self.n),dtype=np.int8).astype(np.float32)*2-1
            self.exact=False
        strata=defaultdict(list)
        for i,r in enumerate(rows):
            strata[next(iter(r["label_counts"])) if d=="ADHD_AliMotie" else "all"].append(i)
        self.weights=np.zeros((BOOT_DRAWS,self.n))
        for ix in strata.values():
            self.weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=BOOT_DRAWS)

    def analyze(self,ca,cb):
        tot=np.rint(ca.sum(2));assert np.allclose(tot,ca.sum(2),atol=1e-9,rtol=0) and np.allclose(tot,cb.sum(2),atol=1e-9,rtol=0)
        mask=tot>0
        diag=np.diagonal(ca-cb,axis1=1,axis2=2)
        delta=100*(np.divide(diag,tot,out=np.zeros_like(diag),where=mask).sum(axis=1)/mask.sum(1))
        mu=delta.mean()
        stat=self.signs@delta.astype(self.signs.dtype)/self.n
        hits=np.count_nonzero(np.abs(stat)>=abs(mu)-1e-5)
        p=hits/len(stat) if self.exact else (hits+1)/(len(stat)+1)
        ci=np.quantile(self.weights@delta/self.n,[.025,.975])
        return dict(delta_pp=float(mu),ci_low=float(ci[0]),ci_high=float(ci[1]),p=float(p),n_subjects=self.n,subject_deltas=delta.tolist())

def write_csv(path,rows,exclude=()):
    fields=list(dict.fromkeys(k for row in rows for k in row if k not in exclude))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tracks",nargs="+",choices=TRACKS,default=list(TRACKS))
    args=ap.parse_args()
    if set(args.tracks)!=set(TRACKS):raise ValueError("Require all three backbones for primary Holm family")
    main_resample=Resampling()
    sens=Resampling(True)
    within={d:WithinTask(d) for d in TASKS}
    global_rows=[]; within_rows=[]; mismatches=[]
    for tr in args.tracks:
        raw,mm=load(tr);mismatches.extend(mm)
        pairs=[("gast_mean",m) for m in METHODS if m!="gast_mean"]+[("gast_tsv","naive"),("gast_cov","naive")]
        for a,b in pairs:
            descriptive=b in REFS
            for metric in METRICS:
                if metric!="ten" and b in ROUTERS:continue
                n,den=numerator(raw,a,b,metric)
                row=dict(backbone=tr,metric=metric,method=a,baseline=b,reference_only=descriptive,**main_resample.analyze(n,den))
                if metric=="ten" and a=="gast_mean" and b=="naive":
                    row.update({f"sensitivity_{k}":v for k,v in sens.analyze(n,den).items()})
                global_rows.append(row)
            local=[]
            for d in TASKS:
                res=within[d].analyze(score(raw,a,d,5),score(raw,b,d,5))
                local.append(dict(backbone=tr,dataset=d,method=a,baseline=b,reference_only=descriptive,**res))
            holm(local)
            within_rows.extend(local)
        print(tr,"statistics complete",flush=True)
    primary=[r for r in global_rows if r["metric"]=="ten" and r["method"]=="gast_mean" and r["baseline"]=="naive"]
    holm(primary,target="p_primary_holm")
    holm(primary,field="sensitivity_p",target="sensitivity_p_primary_holm")
    for metric in METRICS:
        exploratory=[r for r in global_rows if r["metric"]==metric and not r["reference_only"]]
        holm(exploratory,target="p_exploratory_holm")
    export=HERE/"analysis";export.mkdir(exist_ok=True)
    write_csv(export/"macro_contrasts.csv",global_rows)
    write_csv(export/"subject_task_contrasts.csv",within_rows,exclude=("subject_deltas",))
    (export/"subject_task_contrasts.json").write_text(json.dumps(within_rows,indent=2)+"\n")
    (export/"primary.json").write_text(json.dumps(primary,indent=2)+"\n")
    (export/"parity.json").write_text(json.dumps(dict(mismatch_count=len(mismatches),mismatches=mismatches),indent=2)+"\n")
    print("PRIMARY",json.dumps(primary,indent=2),flush=True)
    print("PARITY mismatch count:",len(mismatches),flush=True)

if __name__=="__main__":
    main()
