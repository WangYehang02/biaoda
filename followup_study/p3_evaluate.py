"""Offline labeled evaluation of preregistered P3 real and synthetic batches."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from stats import ROOT, interval, read_json, sha, write_json


P = ROOT/"results"
LAYERS=("q","s","geometry_fixed","geometry_adaptive","latent")
METRICS=("auroc","ap")


def metric(y,score):
    """Single stable sort, all thresholds include complete tie blocks."""
    assert y.shape==score.shape and np.isfinite(score).all()
    order=np.argsort(-score,kind="stable")
    score,truth=score[order],y[order]
    ends=np.r_[np.flatnonzero(score[1:]!=score[:-1]),len(y)-1]+1
    tp=np.r_[0,truth.cumsum(dtype=np.int64)[ends-1]]
    size=np.r_[0,ends]
    fp=size-tp
    assert 0<tp[-1]<len(truth)
    recall=tp/tp[-1]
    precision=np.r_[1.,tp[1:]/size[1:]]
    auc=np.sum(np.diff(fp/fp[-1])*(recall[:-1]+recall[1:]))/2
    ap=np.sum(np.diff(recall)*precision[1:])
    pr_auc=np.sum(np.diff(recall)*(precision[1:]+precision[:-1]))/2
    return dict(auroc=float(auc*100),ap=float(ap*100),pr_auc=float(pr_auc*100))


def key(name):
    return re.sub(r"-\d+$","",name)


def verified_run(graph, seed, cfg, registration):
    source=P/"real"/f"{graph}_s{seed}"
    p=source/"p3"
    r=read_json(p/"receipt.json")
    assert (r["dataset"],r["seed"],r["labels_read"])==(graph,seed,False)
    assert r["protocol_sha256"]==sha(ROOT/"p3_protocol.json")
    assert r["runner_sha256"]==sha(ROOT/"p3_real.py")
    assert r["flow_code_sha256"]==sha(ROOT/"p3_flow.py")
    assert r["input_sha256"]==registration["input_sha256"]
    assert r["p1_receipt_sha256"]==sha(source/"p1/receipt.json")
    assert r["ae_sha256"]==sha(source/"p1/ae.pt")
    assert r["predictions_sha256"]==sha(p/"scores.npz")
    assert r["models_sha256"]==sha(p/"models.pt")
    assert r["query_attribute_perturbation_max"]==r["support_attribute_perturbation_max"]==0
    assert set(r["fits"])==set(cfg["arms"])
    assert len(set(v["parameters"] for v in r["fits"].values()))==1
    return p,r


def real_metrics(cfg, label_dir, manifest):
    registry={g["id"]:g for g in read_json(manifest)["graphs"]}
    metrics_all=[]
    distribution=[]
    velocities=[]
    costs=[]
    source_hashes={}
    for cohort in ("development","holdout"):
        for graph in cfg[f"{cohort}_graphs"]:
            reg=registry[graph]
            label_path=label_dir/f"{graph}.npy"
            assert sha(label_path)==reg["labels_sha256"]
            y=np.load(label_path,allow_pickle=False)
            assert len(y)==reg["nodes"] and (y==1).sum()==reg["positives"]
            for seed in cfg["seeds"]:
                path,r=verified_run(graph,seed,cfg,reg)
                source_hashes[f"{graph}_s{seed}"]=sha(path/"receipt.json")
                base=dict(cohort=cohort,dataset=graph,seed=seed)
                with np.load(path/"scores.npz",allow_pickle=False) as data:
                    mask=data["query_mask"]
                    query=y[mask]
                    eligible=query>=0
                    assert len(np.unique(query[eligible]))==2
                    for source_key in data.files:
                        if source_key=="query_mask":
                            continue
                        arm,layer=source_key.split("/")
                        m=metric(query[eligible],data[source_key][eligible])
                        metrics_all.append(dict(**base,arm=arm,layer=layer,n=int(eligible.sum()),
                                                positives=int((query[eligible]==1).sum()),**m))
                    for arm in cfg["arms"]+["shuffled_inference"]:
                        for steps in cfg["steps"]:
                            for noise in cfg["inference_seeds"]:
                                case=f"{arm}_k{steps}-{noise}"
                                assert all(f"{case}/{layer}" in data.files for layer in LAYERS)
                for arm,m in r["dist"].items():
                    distribution.append(dict(**base,arm=arm,**m))
                for arm,probe in r["fits"].items():
                    for t,value in probe["test_velocity_mse"].items():
                        velocities.append(dict(**base,arm=arm,time=float(t),mse=value))
                    costs.append(dict(**base,arm=arm,seconds=probe["seconds"],parameters=probe["parameters"],
                                      cuda_peak_mib=r["cuda_peak_mib"],run_total_seconds=r["seconds"],
                                      gpu=r["environment"]["gpu"]))
    return metrics_all, distribution, velocities, costs, source_hashes


def contrasts(f,left,right,layer):
    a=f.xs((left,layer),level=("arm","layer"))
    b=f.xs((right,layer),level=("arm","layer"))
    stats={}
    for name in METRICS:
        d=(a[name]-b[name]).unstack()
        stats[name]=dict(macro=interval(d.to_numpy()),graphs={g:interval(row.to_numpy()) for g,row in d.iterrows()})
    return stats


def evaluate_real(cfg,labels,manifest):
    allmetrics,distrib,velocities,costs,source_hashes=real_metrics(cfg,labels,manifest)
    for name,rows in (("scores",allmetrics),("moments",distrib),("velocity",velocities),("cost",costs)):
        pd.DataFrame(rows).to_csv(P/f"p3_real_{name}.csv",index=False)
    df=pd.DataFrame(allmetrics)
    df["arm"]=df.arm.map(key)
    dm=pd.DataFrame(distrib)
    dm["arm"]=dm.arm.map(key)
    result={}
    for cohort,runs in df.groupby("cohort"):
        f=runs.groupby(["dataset","seed","arm","layer"])[list(METRICS)].mean()
        counterparts=cfg["comparators"]+["global","unconditional","shuffled_inference","shuffled_train","combined_residual"]
        summary={}
        for step in cfg["steps"]:
            name=f'{cfg["primary_flow"]}_k{step}'
            for arm in counterparts:
                baseline=f"{arm}_k{step}" if arm in ("unconditional","shuffled_inference","shuffled_train","combined_residual") else arm
                summary[f"{name}_vs_{baseline}"]={l:contrasts(f,name,baseline,l) for l in LAYERS}
        # Same-arm step comparison, and all source variants on the specified primary step.
        for steps in (5,20):
            summary[f"combined_k{steps}_vs_combined_k1"]={l:contrasts(f,f"combined_k{steps}","combined_k1",l) for l in LAYERS}
        for context in ("hop1","hop2","role","attributes","combined_residual","leak_positive_control"):
            k=cfg["primary_steps"]
            summary[f"{context}_k{k}_vs_combined_k{k}"]={l:contrasts(f,f"{context}_k{k}",f"combined_k{k}",l) for l in LAYERS}
        m=dm[dm.cohort==cohort].groupby(["arm"])[[
            "sliced_w2","conditional_mean_rmse","covariance_error","trace_ratio"]].mean()
        means=f.groupby(["arm","layer"]).mean().reset_index().round(8).to_dict(orient="records")
        result[cohort]=dict(contrasts=summary,moments=m.to_dict(orient="index"),scores=means)
    gate=cfg["frozen_gate"]
    base=f'{cfg["primary_flow"]}_k{cfg["primary_steps"]}'
    cases=result["holdout"]["contrasts"]
    decisions={}
    for metric_name in METRICS:
        relevant={}
        for baseline in cfg["comparators"]:
            comparison=cases[f"{base}_vs_{baseline}"]
            stats=comparison[cfg["primary_readout"]][metric_name]
            relevant[baseline]=(stats["macro"]["mean"]>=gate["minimum_delta_points"]
                and stats["macro"]["low"]>0 and
                sum(x["mean"]>0 for x in stats["graphs"].values())>=gate["minimum_positive_graphs"]
                and comparison["q"][metric_name]["macro"]["mean"]>=0)
        shuf=cases[f'{base}_vs_shuffled_inference_k{cfg["primary_steps"]}'][cfg["primary_readout"]][metric_name]
        relevant["correct_vs_shuffled"]=shuf["macro"]["low"]>0
        decisions[metric_name]=relevant
    passed=any(all(v.values()) for v in decisions.values())
    receipt=dict(status="GO" if passed else "NO-GO",gates_by_metric=decisions,real_results=result,
                 verified_runs=source_hashes,protocol_sha256=sha(ROOT/"p3_protocol.json"))
    write_json(P/"p3_real_decision.json",receipt)
    print("P3",receipt["status"],len(source_hashes),"real graph/seed runs",flush=True)


def evaluate_synthetic(cfg):
    frames=[]
    for mech in cfg["synthetic"]["mechanisms"]:
        path=P/f"p3_synthetic_{mech}.csv"
        r=read_json(path.with_suffix(".json"))
        assert r["predictions_sha256"]==sha(path)
        assert r["protocol_sha256"]==sha(ROOT/"p3_protocol.json")
        assert r["runner_sha256"]==sha(ROOT/"p3_synthetic.py")
        assert r["flow_code_sha256"]==sha(ROOT/"p3_flow.py")
        assert r["groups"]==50
        frames.append(pd.read_csv(path))
    data=pd.concat(frames,ignore_index=True)
    metrics=("auroc","ap","mismatch_auroc","shift_auroc","rare_fpr","rare_fpr_support",
             "clean_center_rmse","sliced_w2","covariance_error","trace_ratio")
    grouped=data.groupby(["mechanism","eta","beta","graph_seed","arm","steps"])[list(metrics)].mean()
    rows=[]
    for (mech,eta,beta), x in grouped.groupby(level=("mechanism","eta","beta")):
        f=x.droplevel(("mechanism","eta","beta"))
        for step in cfg["steps"]:
            left=f.xs(("combined",step),level=("arm","steps"))
            for name in ("global_mean","neighbor1","community","mlp_combined","gauss_full_combined_residual",
                         "unconditional","shuffled_inference","combined_residual"):
                right=f.xs((name,step if name in ("unconditional","shuffled_inference","combined_residual") else 0),
                          level=("arm","steps"))
                for metric_name in metrics:
                    rows.append(dict(mechanism=mech,eta=eta,beta=beta,step=step,baseline=name,metric=metric_name,
                                     absolute=float(left[metric_name].mean()), **interval(left[metric_name]-right[metric_name])))
    pd.DataFrame(rows).to_csv(P/"p3_pollution_intervals.csv",index=False)
    print("P3 synthetic",len(grouped.index.droplevel(("arm","steps")).unique()),"graph runs",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("real","synthetic"))
    parser.add_argument("--labels",type=Path)
    parser.add_argument("--manifest",type=Path)
    args=parser.parse_args()
    cfg=read_json(ROOT/"p3_protocol.json")
    if args.kind=="real":
        evaluate_real(cfg,args.labels,args.manifest)
    else:
        evaluate_synthetic(cfg)


if __name__=="__main__":
    main()
