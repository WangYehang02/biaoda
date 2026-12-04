"""P3 stress test across controlled contamination and cross-community edges."""

import argparse
import csv
from pathlib import Path
import platform
import time

import numpy as np
import torch

from p3_flow import Moments, build_arms, draw, fit, gpu, permute_partitions
from real import fit_mlp, gaussians, neighborhood
from stats import ROOT, metrics, read_json, sha, write_json
from synthetic import DEFAULT, fixture, group_mean, inferred


def experiment(mechanism,seed,p,config):
    x,c,centers,support,kind,A=fixture(mechanism,seed,p)
    mean=x[support].mean(0)
    std=x[support].std(0).clip(1e-6)
    z=((x-mean)/std).clip(-10,10).astype(np.float32)
    center=z[support].mean(0)
    h1,n1=neighborhood(A,z,support,center,1)
    h2,n2=neighborhood(A,z,support,center,2)
    m2,_=neighborhood(A,z**2,support,center**2,1)
    # The model context is a graph aggregate of visible support features only.
    core=np.c_[h1,h2,np.log1p(n1),np.log1p(n2),np.log1p(np.asarray(A.sum(1)).ravel())]
    residual=np.c_[core,h1-h2,np.sqrt(np.maximum(m2-h1**2,0))]
    contexts=build_arms(dict(combined=core,combined_residual=residual),z,z,support,seed)
    refs=dict(global_mean=np.broadcast_to(center,z.shape), neighbor1=h1,
              community=group_mean(z,support,inferred(A,seed),center))
    mu,_=fit_mlp(core,z,support,seed)
    refs["mlp_combined"]=mu.clip(-10,10)
    gmean,_=fit_mlp(residual,z,support,seed)
    gmean=gmean.clip(-10,10)
    scale,cov,_,_=gaussians(residual,gmean,z,support,seed)
    settings=dict(config["network"],updates=config["synthetic"]["updates"])
    queries=~support
    primary=c<2
    normal=queries & (kind==0)
    rare=normal & ~primary
    common=normal & primary
    real_centers=(centers[c]-mean)/std
    moment=Moments(z[normal],c[normal])
    results=[]

    def add(name,k,noise,sampled):
        dist=moment.calculate(sampled[normal])
        s=((z-sampled)**2).mean(1)
        a=metrics(kind[queries]>0,s[queries])
        ctx=metrics(kind[queries & (kind!=2)]==1,s[queries & (kind!=2)])
        intr=metrics(kind[queries & (kind!=1)]==2,s[queries & (kind!=1)])
        results.append(dict(mechanism=mechanism,graph_seed=seed,eta=p["eta"],beta=p["beta"],arm=name,
            steps=k,noise=noise,**a,mismatch_auroc=ctx["auroc"],shift_auroc=intr["auroc"],
            rare_fpr=100*float(np.mean(s[rare]>np.quantile(s[common],.95))),
            rare_fpr_support=100*float(np.mean(s[rare]>np.quantile(s[support],.95))),
            clean_center_rmse=float(np.mean((sampled[queries]-real_centers[queries])**2)**.5),
            **dist))

    for name,ref in refs.items():
        add(name,0,0,ref)
    eps={v:np.random.default_rng(v).standard_normal(z.shape).astype(np.float32) for v in config["inference_seeds"]}
    for v,d in eps.items():
        add("gauss_full_combined_residual",0,v,(gmean+(d@cov.T)*scale).clip(-10,10))
    for name in ("unconditional","combined","combined_residual"):
        model,_=fit(z,contexts[name],support,seed,settings)
        readouts={name:contexts[name]}
        if name=="combined":
            readouts["shuffled_inference"]=permute_partitions(contexts[name],support,73351+seed)
        for arm,array in readouts.items():
            for k in config["steps"]:
                for v,noise in eps.items():
                    add(arm,k,v,draw(model,gpu(array),gpu(noise),k))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mechanism",choices=("sbm","degree_corrected"))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    cfg=read_json(ROOT/"p3_protocol.json")
    gate=cfg["synthetic"]
    begin=time.monotonic()
    groups=0
    with args.output.open("x",newline="",encoding="utf8") as f:
        writer=None
        for settings in gate["settings"]:
            for seed in range(gate["seed_start"],gate["seed_start"]+gate["seed_count"]):
                rows=experiment(args.mechanism,seed,dict(DEFAULT,**settings),cfg)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                groups+=1
            print(args.mechanism,settings,groups,"groups",round(time.monotonic()-begin,1),flush=True)
    write_json(args.output.with_suffix(".json"),dict(groups=groups,mechanism=args.mechanism,
        protocol_sha256=sha(ROOT/"p3_protocol.json"),predictions_sha256=sha(args.output),
        runner_sha256=sha(Path(__file__)),flow_code_sha256=sha(ROOT/"p3_flow.py"),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,host=platform.node(),
        seconds=time.monotonic()-begin,all_anomaly_labels_used_for_synthetic_evaluation_only=True))


if __name__=="__main__":
    main()
