"""Freeze label-free UGR scores or evaluate a completed independent cohort."""

import argparse
import csv
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"followup_study"))
from stats import metrics, read_json, sha, write_json
from ugr import adjacency, coordinates, predict, split


def load(path):
    if path.suffix==".pt":
        import torch
        a=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        assert set(a)=={"x","edge_index"}
        return a["x"].numpy(),a["edge_index"].numpy()
    with np.load(path,allow_pickle=False) as a:
        assert set(a.files)=={"x","edge_index"}
        return a["x"],a["edge_index"]


def context_meta(A):
    _,component=connected_components(A,directed=True,connection="weak")
    sizes=np.bincount(component)
    rare=(sizes>=20)&(sizes<=int(.05*A.shape[0]))
    return rare[component], len(sizes), int(rare.sum())


def score(args):
    protocol=read_json(ROOT/"protocol.json")
    info=read_json(args.metadata)
    graph_name=info.get("dataset",info.get("id"))
    assert sha(args.graph)==info.get("graph_sha256",info.get("input_sha256"))
    x,edge=load(args.graph)
    assert np.isfinite(x).all()
    began=time.monotonic()
    A=adjacency(edge,len(x))
    rare, num_comp, rare_comp=context_meta(A)
    params=dict(protocol["primary_ugr"],gamma=protocol["agreement_diagnostic_gamma"])
    args.output.mkdir(parents=True,exist_ok=False)
    for seed in protocol["seed_grid"]:
        start=time.monotonic()
        support=split(len(x),seed,protocol["support_fraction"])
        z=coordinates(x,support)
        outputs,alpha,count,var=predict(A,z,support,params)
        query=~support
        part=args.output/f"s{seed}"
        part.mkdir()
        archive=part/"scores.npz"
        np.savez(archive,query=query,rare_proxy=rare[query],alpha=alpha[query],count=count[query],
            **{f"score_{arm}":v[query] for arm,v in outputs.items()})
        thresholds={arm:float(np.quantile(v[support],.95)) for arm,v in outputs.items()}
        write_json(part/"receipt.json",dict(dataset=graph_name,seed=seed,labels_read=False,
            input_sha256=info.get("graph_sha256",info.get("input_sha256")),predictions_sha256=sha(archive),
            protocol_sha256=sha(ROOT/"protocol.json"),metadata_sha256=sha(args.metadata),
            runner_sha256=sha(Path(__file__)),reference_code_sha256=sha(ROOT/"ugr.py"),thresholds=thresholds,
            n=len(x),edges_as_supplied=int(edge.shape[1]),unique_incoming_edges=int(A.nnz),
            rare_components=rare_comp,components=num_comp,seconds=time.monotonic()-start,
            py=platform.python_version(),numpy=np.__version__,host=platform.node(),
            mean_alpha=float(alpha[query].mean()),isolated_support_queries=float((count[query]==0).mean()),
            dispersion_median=float(np.median(var[query]))))
        print(graph_name,seed,round(time.monotonic()-start,1),flush=True)
    print(graph_name,"done",round(time.monotonic()-began,1),flush=True)


def population_fpr(scores,threshold,labels,mask):
    select=(labels==0)&mask
    n=int(select.sum())
    return (n,100*float((scores[select]>threshold).mean())) if n else (0,None)


def homophily(edge, labels):
    eligible=0
    same=0
    ps,pt=np.zeros(2,np.int64),np.zeros(2,np.int64)
    for i in range(0,edge.shape[1],1_000_000):
        a,b=labels[edge[:,i:i+1_000_000]]
        ok=(a>=0)&(b>=0)
        a,b=a[ok]>0,b[ok]>0
        eligible+=len(a)
        same+=int((a==b).sum())
        ps+=[int((~a).sum()),int(a.sum())]
        pt+=[int((~b).sum()),int(b.sum())]
    observed=same/eligible
    chance=(ps/eligible)@(pt/eligible)
    return dict(edges_with_eligible_endpoints=eligible,label_agreement=float(observed),
                degree_conditioned_chance=float(chance),adjusted=float((observed-chance)/(1-chance)))


def evaluate(args):
    protocol=read_json(ROOT/"protocol.json")
    info=read_json(args.metadata)
    assert sha(args.labels)==info.get("labels_sha256",info.get("label_sha256"))
    y=np.load(args.labels,allow_pickle=False)
    true_rare=np.load(args.rare,allow_pickle=False) if args.rare else None
    rows={}
    for seed in protocol["seed_grid"]:
        run=args.output/f"s{seed}"
        receipt=read_json(run/"receipt.json")
        assert sha(args.metadata)==receipt["metadata_sha256"]
        assert receipt["protocol_sha256"]==sha(ROOT/"protocol.json") and not receipt["labels_read"]
        assert receipt["reference_code_sha256"]==sha(ROOT/"ugr.py")
        assert sha(run/"scores.npz")==receipt["predictions_sha256"]
        with np.load(run/"scores.npz",allow_pickle=False) as p:
            query=p["query"]
            subset=y[query]
            eligible=subset>=0
            rare=p["rare_proxy"] if true_rare is None else true_rare[query]
            table=[]
            for arm,threshold in receipt["thresholds"].items():
                values=p[f"score_{arm}"]
                base=metrics(subset[eligible]>0,values[eligible])
                common=~rare
                n_r, f_r=population_fpr(values,threshold,subset,rare)
                n_c, f_c=population_fpr(values,threshold,subset,common)
                common_p95=np.quantile(values[(subset==0)&common],.95)
                _,f_r_equal=population_fpr(values,common_p95,subset,rare)
                outcome=dict(dataset=receipt["dataset"],seed=seed,arm=arm,**base,
                    normal_rare=n_r,normal_common=n_c,fpr_rare=f_r,fpr_common=f_c,
                    fpr_rare_at_common_p95=f_r_equal,n_evaluated=int(eligible.sum()),
                    n_positive=int((subset>0).sum()),mean_alpha=receipt["mean_alpha"],
                    no_visible_neighbor_fraction=receipt["isolated_support_queries"],threshold=threshold)
                if true_rare is not None:
                    for code,name in ((1,"context"),(2,"structure")):
                        mask=np.isin(subset,(0,code))
                        m=metrics(subset[mask]==code,values[mask])
                        outcome.update({f"{name}_{k}":v for k,v in m.items()})
                table.append(outcome)
            rows[seed]=table
    all_rows=[r for v in rows.values() for r in v]
    with (args.output/"metrics.csv").open("w",newline="",encoding="utf8") as file:
        writer=csv.DictWriter(file,fieldnames=all_rows[0].keys())
        writer.writeheader(); writer.writerows(all_rows)
    x,edge=load(args.graph)
    assert len(x)==len(y)
    write_json(args.output/"evaluation.json",dict(dataset=all_rows[0]["dataset"],nodes=len(x),n_features=x.shape[1],
        all_edges=edge.shape[1],rare_basis="arXiv topic size" if true_rare is not None else "weak-component size",
        protocol_sha256=sha(ROOT/"protocol.json"),labels_sha256=sha(args.labels),**homophily(edge,y)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("score","evaluate"))
    p.add_argument("graph",type=Path)
    p.add_argument("metadata",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--labels",type=Path)
    p.add_argument("--rare",type=Path)
    a=p.parse_args()
    (score if a.stage=="score" else evaluate)(a)
