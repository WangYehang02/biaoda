"""Evaluate one frozen real-graph cohort with graph-registered labels."""

import argparse
import re
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import spearmanr

from stats import ROOT, interval, metrics, read_json, sha, write_json

RESULTS = ROOT/"results"
METRICS = ("auroc","ap")
REAL_LAYERS = ("q","s","geometry_fixed","geometry_adaptive","latent")


def base_arm(name):
    return re.sub(r"-\d+$","",name)


def load(stage,cohort,labels,assets):
    protocol=read_json(ROOT/"protocol.json")
    graphs=protocol[f"real_{cohort}_graphs"]
    manifest={g["id"]:g for g in read_json(assets)["graphs"]}
    rows,timings,stability=[],[],[]
    for graph in graphs:
        label=labels/f"{graph}.npy"
        reg=manifest[graph]
        assert sha(label)==reg["labels_sha256"],graph
        y=np.load(label,allow_pickle=False)
        assert len(y)==reg["nodes"] and (y==1).sum()==reg["positives"]
        for seed in protocol["training_seeds"]:
            folder=RESULTS/"real"/f"{graph}_s{seed}"/stage
            meta=read_json(folder/"receipt.json")
            path=folder/"scores.npz"
            for field,expected in (("dataset",graph),("seed",seed),("stage",stage),
                                   ("input_sha256",reg["input_sha256"]),("labels_read",False),
                                   ("protocol_sha256",sha(ROOT/"protocol.json")),
                                   ("config_sha256",sha(ROOT/"real_config.json"))):
                assert meta[field]==expected,(graph,seed,field)
            assert sha(path)==meta["predictions_sha256"]
            assert meta["perturbation_context_max"]==meta["perturbation_support_target_max"]==0
            with np.load(path,allow_pickle=False) as scores:
                query=scores["query_mask"]
                assert np.count_nonzero(query)==meta["query_count"]
                eligible=query & (y>=0)
                assert np.unique(y[eligible]).tolist()==[0,1],(graph,seed,"classes")
                ids=dict(dataset=graph,seed=seed,eligible=int(eligible.sum()), positives=int((y[eligible]==1).sum()))
                for key in scores.files:
                    if key=="query_mask":
                        continue
                    arm,layer=key.split("/")
                    score=scores[key][eligible]
                    rows.append(dict(**ids,arm=arm,layer=layer,**metrics(y[eligible],score)))
                    if arm.endswith("-1729"):
                        other=arm.replace("-1729","-2027")
                        rho=spearmanr(score,scores[f"{other}/{layer}"][eligible]).statistic
                        stability.append(dict(**ids,arm=base_arm(arm),layer=layer,spearman=rho))
            timings.append(dict(**ids,seconds=meta["seconds"],peak_cuda_mib=meta["peak_cuda_mib"],
                               gpu=meta["environment"]["gpu"],torch=meta["environment"]["torch"]))
    stem=f"{stage}_{cohort}"
    data=pd.DataFrame(rows)
    data.to_csv(RESULTS/f"{stem}_per_seed.csv",index=False)
    pd.DataFrame(timings).to_csv(RESULTS/f"{stem}_cost.csv",index=False)
    if stability:
        pd.DataFrame(stability).to_csv(RESULTS/f"{stem}_stability.csv",index=False)
    data["arm"]=data.arm.map(base_arm)
    return data.groupby(["dataset","seed","arm","layer"])[list(METRICS)].mean()


def delta(f,arm,base,layer,metric):
    return (f.xs((arm,layer),level=("arm","layer"))[metric]-
            f.xs((base,layer),level=("arm","layer"))[metric]).unstack()


def compare(f,arm,base):
    result={}
    for layer in REAL_LAYERS:
        result[layer]={}
        for metric in METRICS:
            values=delta(f,arm,base,layer,metric)
            ys={ds:interval(c.to_numpy()) for ds,c in values.iterrows()}
            result[layer][metric]=dict(macro=interval(values.to_numpy()),graphs=ys)
    return result


def select(f):
    mean=f.xs("geometry_fixed",level="layer").groupby("arm").mean()
    mean["selection"]=mean.mean(axis=1)
    simple=[a for a in mean.index if a!="global" and not a.startswith("gauss") and a!="shuffled_context"]
    priority=["neighbor1","neighbor2","community"]
    complex_arms=[a for a in mean.index if a.startswith("gauss")]
    best_simple=sorted(simple,key=lambda a:(-mean.loc[a,"selection"],a not in priority,a))[0]
    best_complex=sorted(complex_arms,key=lambda a:(-mean.loc[a,"selection"],a))[0]
    freeze=dict(simple=best_simple,complex=best_complex,
                rule=read_json(ROOT/"real_config.json")["model_selection"],
                development=mean.round(8).to_dict(orient="index"),
                frozen_protocol_sha256=sha(ROOT/"protocol.json"),
                frozen_config_sha256=sha(ROOT/"real_config.json"))
    freeze["development_complex_minus_simple"]=compare(f,best_complex,best_simple)
    freeze["development_simple_minus_global"]=compare(f,best_simple,"global")
    return freeze


def p2_gate(c):
    passing=[]
    for name in METRICS:
        formal=c["geometry_fixed"][name]
        q=c["q"][name]["macro"]
        count=sum(g["mean"]>0 for g in formal["graphs"].values())
        if (formal["macro"]["mean"] >= .5 and formal["macro"]["low"] > 0
                and q["mean"] >= 0 and count >= len(formal["graphs"])/2):
            passing.append(name)
    return passing


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("p1","p2"))
    p.add_argument("cohort",choices=("development","held_out"))
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--assets-manifest",type=Path,required=True)
    args=p.parse_args()
    f=load(args.stage,args.cohort,args.labels,args.assets_manifest)
    out=RESULTS/f"{args.stage}_{args.cohort}_decision.json"
    context=dict(neighbor_minus_global=compare(f,"neighbor1","global"),
                 community_minus_global=compare(f,"community","global"),
                 community_minus_shuffled=compare(f,"community","shuffled_context"))
    if args.stage=="p1":
        summary=context
    elif args.cohort=="development":
        summary=select(f)
    else:
        frozen=read_json(RESULTS/"p2_development_decision.json")
        assert frozen["frozen_protocol_sha256"]==sha(ROOT/"protocol.json")
        assert frozen["frozen_config_sha256"]==sha(ROOT/"real_config.json")
        c=compare(f,frozen["complex"],frozen["simple"])
        passing=p2_gate(c)
        summary=dict(simple=frozen["simple"],complex=frozen["complex"],
                     frozen_selection_sha256=sha(RESULTS/"p2_development_decision.json"),
                     complex_minus_simple=c,simple_minus_global=compare(f,frozen["simple"],"global"),
                     p3_decision="GO" if passing else "NO-GO", passing_metrics=passing,
                     **context)
    write_json(out,summary)
    print(out)


if __name__=="__main__":
    main()
