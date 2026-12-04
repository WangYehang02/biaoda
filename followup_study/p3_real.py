"""Label-free P3 phenotyping on each frozen support/query graph split."""

import argparse
import os
from pathlib import Path
import platform
import time

import networkx as nx
import numpy as np
import torch
from torch import nn

from stats import ROOT, read_json, sha, write_json
from real import (GraphAE, Scorer, adjacency, assemble_graph, build_context,
                  community_reference, fit_mlp, fit_or_read_ae, gaussians, prepare_geometry_state)
from p3_flow import Moments, build_arms, cohorts, draw, endpoint_errors, fit, gpu, permute_partitions


def attach_query(sc, name, samples, alpha, mask):
    sc.add(name,samples,alpha)
    for layer in ("q","s","geometry_fixed","geometry_adaptive","latent"):
        key = f"{name}/{layer}"
        sc.scores[key] = sc.scores[key][~mask]


def energy(target, draws):
    fit = sum(np.linalg.norm(target-a,axis=1) for a in draws)/len(draws)
    diversity = sum(np.linalg.norm(a-b,axis=1) for i,a in enumerate(draws) for b in draws[i+1:])
    return fit-diversity/(len(draws)*(len(draws)-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph")
    p.add_argument("seed",type=int)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    os.environ["FMGAD_ZERO_NORM_SUBGRADIENT"]="1"
    protocol = read_json(ROOT/"p3_protocol.json")
    assert args.graph in protocol["development_graphs"]+protocol["holdout_graphs"]
    assert args.seed in protocol["seeds"]
    reg = next(r for r in read_json(args.assets/"manifest.json")["graphs"] if r["id"]==args.graph)
    source = args.assets/"inputs"/f"{args.graph}.npz"
    assert sha(source)==reg["input_sha256"]
    with np.load(source,allow_pickle=False) as f:
        assert set(f.files)=={"x","edge_index"}
        x, edge = f["x"], f["edge_index"]
    assert x.shape==(reg["nodes"],reg["features"])
    cfg=read_json(ROOT/"real_config.json")
    cfg=dict(cfg["ae"],**cfg["by_graph"].get(args.graph,{}))
    root=args.output
    pt=root/"p1"/"ae.pt"
    p1=read_json(pt.parent/"receipt.json")
    assert (p1["dataset"],p1["seed"],p1["labels_read"],p1["input_sha256"],p1["ae_sha256"])==(
        args.graph,args.seed,False,reg["input_sha256"],sha(pt))
    assert p1["perturbation_context_max"]==p1["perturbation_support_target_max"]==0
    dest=root/"p3"
    dest.mkdir(exist_ok=False)
    begun=time.monotonic()
    # Published CSR execution preserves the GCN operation and bounds the
    # message tensor on wide input graphs. All P3 scoring uses this path.
    from sparse_execution import install
    install()
    g=assemble_graph(x,edge,args.seed)
    ae=fit_or_read_ae(g,cfg,pt,"p3")
    geom,geometry_sha=prepare_geometry_state(x,edge,args.assets,args.graph)
    mask=g["mask"]
    A=adjacency(edge,len(x))
    ae_cpu=GraphAE(x.shape[1],cfg["width"],dropout=cfg["dropout"],act=nn.LeakyReLU(.1))
    ae_cpu.load_state_dict(torch.load(pt,map_location="cpu",weights_only=True))
    ae_cpu.eval().requires_grad_(False)
    local=g["local"].cpu()
    h=build_context(g["x"][g["support"]].cpu(),local,mask,ae_cpu,A)
    ids=(~g["support"]).nonzero().flatten()
    old=g["x"][ids].clone()
    g["x"][ids]=torch.flip(old,dims=(1,))+.37
    control=build_context(g["x"][g["support"]].cpu(),local,mask,ae_cpu,A)
    g["x"][ids]=old
    del old,ae_cpu
    leak=max(float(np.max(np.abs(h["context"][c]-control["context"][c]))) for c in h["context"])
    support_error=float(np.max(np.abs(h["train_z"]-control["train_z"])))
    assert leak==support_error==0
    h["mean"],h["scale"]=h["mean"].cuda(),h["scale"].cuda()
    with torch.no_grad():
        encoded=ae.encode(g["x"],g["edges"])
        h["z"]=((encoded-h["mean"])/h["scale"]).clamp(-10,10).cpu().numpy()
    target=h["train_z"]
    query=h["z"][~mask]
    contexts=build_arms(h["context"],h["z"],target,mask,args.seed)
    moment=Moments(query,cohorts(h["context"]["combined"],mask)[~mask])
    sc=Scorer(g,ae,h,geom,cfg["smoothing"])
    distribution={}
    fit_records={}
    weights={}

    def add(name,ref):
        if not np.isfinite(ref).all():
            raise FloatingPointError(name)
        attach_query(sc,name,ref,cfg["alpha"],mask)
        distribution[name]=moment.calculate(ref[~mask])

    center=np.broadcast_to(h["global_z"],h["z"].shape).copy()
    add("global",center)
    community,_=community_reference(A,target,mask,h["global_z"])
    add("community",community)
    add("neighbor1",h["first"])
    mlp, weights["mlp_combined"]=fit_mlp(h["context"]["combined"],target,mask,args.seed)
    add("mlp_combined",mlp.clip(-10,10))
    context=h["context"]["combined_residual"]
    gaussian_mu,weights["gauss_mean"]=fit_mlp(context,target,mask,args.seed)
    gaussian_mu=gaussian_mu.clip(-10,10)
    scale,cov,weights["gauss_variance"],shrink=gaussians(context,gaussian_mu,target,mask,args.seed)
    gauss_samples=[]
    noises={seed:np.random.default_rng(seed).standard_normal(h["z"].shape).astype(np.float32)
            for seed in protocol["inference_seeds"]}
    for seed,noise in noises.items():
        name=f"gauss_full_combined_residual-{seed}"
        ref=(gaussian_mu+(noise@cov.T)*scale).clip(-10,10).astype(np.float32)
        add(name,ref)
        gauss_samples.append(ref[~mask])
    sc.scores["gauss_full_combined_residual/energy"]=energy(query,gauss_samples)
    flow_settings=protocol["network"]
    eps={s:gpu(a) for s,a in noises.items()}
    for name in protocol["arms"]:
        model, rec=fit(target,contexts[name],mask,args.seed,flow_settings)
        weights[name]={k:v.detach().cpu() for k,v in model.state_dict().items()}
        rec["test_velocity_mse"]=endpoint_errors(model,h["z"],contexts[name],~mask,args.seed)
        fit_records[name]=rec
        readouts={name:contexts[name]}
        if name=="combined":
            readouts["shuffled_inference"]=permute_partitions(contexts[name],mask,73351+args.seed)
        for arm, data in readouts.items():
            c=gpu(data)
            for k in protocol["steps"]:
                samples=[]
                for seed,noise in eps.items():
                    result=draw(model,c,noise,k)
                    add(f"{arm}_k{k}-{seed}",result)
                    samples.append(result[~mask])
                sc.scores[f"{arm}_k{k}/energy"]=energy(query,samples)
        print(args.graph,args.seed,name,round(time.monotonic()-begun,1),flush=True)
    with (dest/"scores.npz").open("xb") as stream:
        np.savez_compressed(stream,query_mask=~mask,**sc.scores)
    torch.save(weights,dest/"models.pt")
    write_json(dest/"receipt.json",dict(dataset=args.graph,seed=args.seed,labels_read=False,
        protocol_sha256=sha(ROOT/"p3_protocol.json"), input_sha256=sha(source),
        p1_receipt_sha256=sha(pt.parent/"receipt.json"),ae_sha256=sha(pt),
        predictions_sha256=sha(dest/"scores.npz"),models_sha256=sha(dest/"models.pt"),
        runner_sha256=sha(Path(__file__)),flow_code_sha256=sha(ROOT/"p3_flow.py"),
        geometry_sha256=geometry_sha,geometry_anchor=sc.anchor,scoring_heads=sc.diagnostics,
        graph_backend="published sparse_execution CSR, Gram structure",
        query_attribute_perturbation_max=leak,support_attribute_perturbation_max=support_error,
        gaussian_oas_shrinkage=shrink,dist=distribution,fits=fit_records,score_seconds=sc.timings,
        cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-begun,
        environment=dict(host=platform.node(),torch=torch.__version__,python=platform.python_version(),
                         numpy=np.__version__,nx=nx.__version__,gpu=torch.cuda.get_device_name(),
                         physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))))
    print(args.graph,args.seed,"complete",round(time.monotonic()-begun,1),flush=True)


if __name__=="__main__":
    main()
