"""Verify scoring receipts before opening independently registered labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from common import ROOT, digest_array, full_noise, protocol, rank01, read_json, sha, write_json


METRICS=("ap","auroc","pr_auc")
CONDITIONED=("CFM_C","CFM_CR","MLP_C","MLP_CR","Gaussian_C","Gaussian_CR")
OLD={"global":"global","community":"community","original_CFM20":"combined_k20"}
DIAGNOSTICS=("CFM_U","CFM_SHUFFLED_TRAIN")


def metrics(y,score):
    assert score.shape==y.shape and np.isfinite(score).all()
    p,r,_=precision_recall_curve(y,score)
    return dict(auroc=100*roc_auc_score(y,score),ap=100*average_precision_score(y,score),
                pr_auc=100*trapezoid(p[::-1],r[::-1]))


def score_grid(args,cfg,lock):
    inventory=read_json(args.assets_audit)
    graphs=cfg["development"] if args.stage=="development" else cfg["history_if_go"]
    manifest=read_json(args.manifest)
    registry={x["id"]:x for x in manifest["graphs"]}
    noise_hashes={}
    verified=[]
    # First verify all the scoring artifacts, with no evaluation labels open.
    for graph in graphs:
        for seed in cfg["training_seeds"]:
            tag=f"{graph}_s{seed}"
            run=args.predictions/tag
            rec=read_json(run/"receipt.json")
            file=run/"predictions.npz"
            assert (rec["graph"],rec["seed"],rec["stage"],rec["labels_read"],rec["readout_protocol_sha256"]) == (
                   graph,seed,args.stage,False,lock)
            assert rec["scorer_sha256"]==sha(ROOT/"score_readout.py")
            assert rec["denoising_sha256"]==sha(ROOT/"denoising.py")
            assert rec["output_sha256"]==sha(file)
            assert rec["input_sha256"]==registry[graph]["input_sha256"]
            if args.stage=="development":
                entry=inventory["groups"][tag]
                assert rec["asset_hashes"]==entry["asset_hashes"]
                for key in ("query_indices_sha256","query_mask_sha256"):
                    assert rec[key]==entry[key]
                assert rec["fixed_anchor"]==entry["original_head"]
            assert rec["legal_context_change_max"]==rec["support_target_change_max"]==0
            with np.load(file,allow_pickle=False) as v:
                node=v["query_indices"]
                mask=v["query_mask"]
                assert np.array_equal(np.flatnonzero(mask),node)
                assert digest_array(node)==rec["query_indices_sha256"]
                assert digest_array(mask)==rec["query_mask_sha256"]
                shuffled=v["shuffle_query_source"]
                assert digest_array(shuffled)==rec["shuffle_sha256"]
                np.testing.assert_array_equal(np.sort(shuffled),node)
                np.testing.assert_array_equal(v["times"],cfg["times"])
                np.testing.assert_array_equal(v["noise_seeds"],cfg["noise_seeds"])
                assert digest_array(v["target_z"])==rec["query_z_sha256"]
                key=(graph,rec["width"],rec["query_mask_sha256"])
                if key not in noise_hashes:
                    noise=full_noise((len(mask),rec["width"]),cfg["noise_seeds"])
                    noise_hashes[key]=([digest_array(n) for n in noise],[digest_array(n[mask]) for n in noise])
                assert noise_hashes[key]==(rec["full_noise_sha256"],rec["query_noise_sha256"])
                anchor=rank01(v["old/global/geometry_fixed"])
                np.testing.assert_array_equal(anchor,v["old/global/rank01"])
                beta=cfg["fusion"]["beta"]
                for method in rec["compared_arms"]:
                    energy=v[f"{method}/t_noise_mse"]
                    score=v[f"{method}/direct"]
                    assert energy.shape==(len(cfg["times"]),len(cfg["noise_seeds"]),len(node))
                    np.testing.assert_allclose(score,energy.mean((0,1)),rtol=1e-11,atol=1e-12)
                    np.testing.assert_allclose(energy.mean(1),v[f"{method}/bias_mse"]+v[f"{method}/noise_variance"],
                                               rtol=1e-11,atol=1e-12)
                    np.testing.assert_array_equal(v[f"{method}/fused"],(1-beta)*anchor+beta*rank01(score))
            verified.append((graph,seed,rec,file))
    scores, timing, by_time, per_draw = [],[],[],[]
    historic=read_json(args.archive_protocol)
    label_cache={}
    if args.archived_metrics:
        archive_metrics=pd.read_csv(args.archived_metrics).set_index(["dataset","seed","arm","layer"])
    else:
        archive_metrics=None
    for graph,seed,rec,file in verified:
        base={"dataset":graph,"seed":seed,"cohort":args.stage}
        if graph not in label_cache:
            paths=args.labels/f"{graph}.npy"
            assert sha(paths)==registry[graph]["labels_sha256"]
            label_cache[graph]=np.load(paths,allow_pickle=False)
            assert set(np.unique(label_cache[graph])) <= {-1,0,1}
        with np.load(file,allow_pickle=False) as v:
            node=v["query_indices"]
            y=label_cache[graph][node]
            keep=y>=0
            labels=y[keep]
            assert set(np.unique(labels))=={0,1}
            base.update(n_query=len(y),n_eligible=int(keep.sum()),n_positive=int((labels==1).sum()))
            for method in rec["compared_arms"]:
                for layer in ("direct","fused"):
                    scores.append(dict(**base,method=method,layer=layer,**metrics(labels,v[f"{method}/{layer}"][keep])))
                for i,at in enumerate(cfg["times"]):
                    t_noise=v[f"{method}/t_noise_mse"][i]
                    bias=v[f"{method}/bias_mse"][i]
                    variance=v[f"{method}/noise_variance"][i]
                    err=t_noise.mean(0)
                    measures={}
                    for name,arr in (("bias",bias),("variance",variance),("residual",err)):
                        for group,mask in (("normal",y==0),("anomaly",y==1),("query",np.ones(len(y),bool))):
                            measures[f"{name}_{group}_mean"]=float(arr[mask].mean())
                    by_time.append(dict(**base,method=method,time=at,**measures,
                                        **metrics(labels,err[keep])))
            for label,key in OLD.items():
                for layer in ("q","s","geometry_fixed","latent"):
                    names=([f"{key}-{n}" for n in historic["inference_seeds"]]
                           if label=="original_CFM20" else [key])
                    values=[]
                    for name in names:
                        m=metrics(labels,v[f"old/{name}/{layer}"][keep])
                        if archive_metrics is not None:
                            saved=archive_metrics.loc[(graph,seed,name,layer)]
                            for metric in METRICS:
                                assert abs(m[metric]-float(saved[metric]))<5e-9,(graph,seed,name,layer,metric)
                        values.append(m)
                        per_draw.append(dict(**base,method=label,reference_draw=name,layer=layer,**m))
                    scores.append(dict(**base,method=label,layer=layer,
                                       **{m:np.mean([row[m] for row in values]) for m in METRICS}))
            for key in v.files:
                if key.startswith("diagnostic/"):
                    scores.append(dict(**base,method=key.split("/")[1],layer="diagnostic",**metrics(labels,v[key][keep])))
        timing.append(dict(**base,device=rec["environment"]["gpu"],seconds=rec["seconds"],memory_mib=rec["peak_cuda_mib"],
                           input_sha256=rec["input_sha256"],prediction_sha256=rec["output_sha256"],receipt_sha256=sha(file.with_name("receipt.json"))))
    return pd.DataFrame(scores),pd.DataFrame(timing),pd.DataFrame(by_time),pd.DataFrame(per_draw)


def compare_all(scores,cfg,stage):
    graphs=cfg["development"] if stage=="development" else cfg["history_if_go"]
    seeds=cfg["training_seeds"]
    rng=np.random.default_rng(cfg["bootstrap"]["seed"])
    b=cfg["bootstrap"]["repetitions"]
    gi=rng.integers(len(graphs),size=(b,len(graphs),1))
    si=rng.integers(len(seeds),size=(b,1,len(seeds)))
    indices_sha=dict(graph_indices_sha256=digest_array(gi),seed_indices_sha256=digest_array(si))
    cache={}
    for (a,l),frame in scores.groupby(["method","layer"]):
        if len(frame)==len(graphs)*len(seeds):
            cache[(a,l)]={k:frame.pivot(index="dataset",columns="seed",values=k).loc[graphs,seeds].to_numpy() for k in METRICS}
    baselines=[(a,"geometry_fixed") for a in OLD]
    comparisons=set()
    for a in CONDITIONED+DIAGNOSTICS:
        for layer in ("direct","fused"):
            for r in baselines:
                comparisons.add(((a,layer),r))
    additional=[("CFM_C","MLP_C"),("CFM_C","Gaussian_C"),("CFM_CR","CFM_C"),
                ("CFM_CR","MLP_C"),("CFM_CR","Gaussian_C"),("CFM_CR","MLP_CR"),
                ("CFM_CR","Gaussian_CR"),("CFM_C","CFM_U"),("CFM_CR","CFM_U"),
                ("CFM_C","CFM_SHUFFLED_TRAIN"),("CFM_CR","CFM_SHUFFLED_TRAIN")]
    for left,right in additional+[(a,a+"_SHUFFLE") for a in CONDITIONED]:
        for layer in ("direct","fused"):
            comparisons.add(((left,layer),(right,layer)))
    effects, by_graph, unavailable, gate = [],[],[],{}
    for a,z in sorted(comparisons):
        ident=dict(candidate=a[0],candidate_layer=a[1],comparator=z[0],comparator_layer=z[1])
        if a not in cache or z not in cache:
            unavailable.append(ident)
            continue
        rows={}
        for metric in METRICS:
            delta=cache[a][metric]-cache[z][metric]
            graph_means=delta.mean(1)
            best=min(range(len(graphs)),key=lambda j:(-graph_means[j],graphs[j]))
            lower,upper=np.quantile(delta[gi,si].mean((1,2)),[.025,.975])
            row=dict(**ident,metric=metric,macro_delta_pp=float(graph_means.mean()),
                     lower95_pp=float(lower),upper95_pp=float(upper),positive_graphs=int((graph_means>0).sum()),
                     max_gain_graph=graphs[best],drop_max_gain_graph_pp=float(np.delete(graph_means,best).mean()),
                     groups=len(graphs)*len(seeds))
            rows[metric]=row
            effects.append(row)
            for graph,m in zip(graphs,graph_means):
                by_graph.append(dict(**ident,metric=metric,dataset=graph,delta_pp=float(m)))
        rule=cfg["decisions"]
        gate[(a,z)]=dict(comparison=ident, ap_pp=rows["ap"]["macro_delta_pp"],
              ap_lower95_pp=rows["ap"]["lower95_pp"], auc_pp=rows["auroc"]["macro_delta_pp"],
              positive_graphs=rows["ap"]["positive_graphs"],drop_best_graph_ap_pp=rows["ap"]["drop_max_gain_graph_pp"],
              checks=dict(ap_gain=rows["ap"]["macro_delta_pp"]>=rule["minimum_ap_gain_pp"],
                          ap_ci=rows["ap"]["lower95_pp"]>rule["require_ap_ci_lower_gt"],
                          two_positive_graphs=rows["ap"]["positive_graphs"]>=rule["minimum_positive_graphs"],
                          auroc_floor=rows["auroc"]["macro_delta_pp"]>=rule["minimum_auroc_change_pp"]))
    return pd.DataFrame(effects),pd.DataFrame(by_graph),gate,unavailable,indices_sha


def decide(gate,cfg,scores,stage):
    rows={}
    simple=cfg["decisions"]["flow_required_simple_baselines"]
    for a in CONDITIONED:
        old=[(m,"geometry_fixed") for m in OLD]
        required=old+[(m,"fused") for m in simple.get(a,[])]
        main=[gate.get(((a,"fused"),r)) for r in required]
        condition=gate.get(((a,"fused"),(a+"_SHUFFLE","fused")))
        condition_pass=condition is not None and condition["ap_pp"]>0
        usable=all(m is not None for m in main) and condition is not None
        passes=usable and condition_pass and all(all(m["checks"].values()) for m in main)
        fused=scores[(scores.method==a)&(scores.layer=="fused")]
        rows[a]=dict(status="PASS" if passes else ("FAIL" if usable else "NOT_EVALUABLE"), comparisons=main,
                     missing_required=[m for m,r in zip(required,main) if r is None],
                     matched_inference_shuffle=condition, context_direction_pass=condition_pass,
                     macro_fused_ap=float(fused.groupby("dataset").ap.mean().mean()) if len(fused) else None)
    passing=[a for a in CONDITIONED if rows[a]["status"]=="PASS"]
    winner=min(passing,key=lambda a:(-rows[a]["macro_fused_ap"],a)) if passing else None
    final="GO_FOR_HISTORICAL_REVIEW" if winner else "STOP"
    if stage=="historical":
        final="HISTORICAL_ONLY_NO_NEW_HOLDOUT"
    return dict(stage=stage, decision=final,candidate=winner,candidates=rows,
                rare_normal="NOT_EVALUABLE: real cohorts lack verified rare-normal membership; P3 synthetic weights were not preserved",
                paired_graphs=int(scores.dataset.nunique()),training_groups=scores[["dataset","seed"]].drop_duplicates().shape[0])


def main(args):
    cfg,lock=protocol()
    per_seed,records,by_time,draws=score_grid(args,cfg,lock)
    e,g,gate,unavailable,indices=compare_all(per_seed,cfg,args.stage)
    outcome=decide(gate,cfg,per_seed,args.stage)
    args.output.mkdir(exist_ok=False,parents=True)
    tables={"per_seed_metrics":per_seed,"paired_effects":e,"by_graph_effects":g,
            "by_time_diagnostics":by_time,"original_path_per_draw":draws,"runtime_and_hashes":records}
    for name,frame in tables.items():
        frame.to_csv(args.output/(name+".csv"),index=False)
    outcome.update(readout_protocol_sha256=lock, evaluator_sha256=sha(__file__),
                   bootstrap_indices=indices,unavailable_comparisons=unavailable)
    write_json(args.output/"decision.json",outcome)
    print(outcome["decision"],outcome["candidate"],outcome["training_groups"], "verified group metrics;",len(e),"paired rows")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("predictions","labels","manifest","assets-audit","archive-protocol","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--archived-metrics",type=Path)
    p.add_argument("--stage",choices=("development","historical"),default="development")
    main(p.parse_args())
