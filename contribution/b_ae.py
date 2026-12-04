"""Re-use P1 frozen weights on known stress graphs, with no neural fitting."""

import argparse
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
CONTEXT_CODE=Path(os.environ.get("FMGAD_CONTEXT_CODE",ROOT.parent/"followup_study"))
sys.path.insert(0,str(CONTEXT_CODE))
from stats import read_json,sha,write_json
from real import GraphAE,Scorer,adjacency,assemble_graph,prepare_geometry_state
from ugr import references


@torch.no_grad()
def run(a):
    began=time.monotonic()
    cfg=read_json(CONTEXT_CODE/"real_config.json")["ae"]
    protocol=read_json(ROOT/"protocol.json")
    asset=a.assets/"inputs"/f"{a.dataset}.npz"
    reg=next(r for r in read_json(a.assets/"manifest.json")["graphs"] if r["id"]==a.dataset)
    assert sha(asset)==reg["input_sha256"]
    with np.load(asset,allow_pickle=False) as f:
        x,e=f["x"],f["edge_index"]
    g=assemble_graph(x,e,a.seed)
    mask=g["mask"]
    pt=a.checkpoint/"ae.pt"
    baseline=read_json(a.checkpoint/"receipt.json")
    assert baseline["ae_sha256"]==sha(pt) and not baseline["labels_read"]
    assert baseline["input_sha256"]==reg["input_sha256"]
    from sparse_execution import install
    install()
    ae=GraphAE(x.shape[1],cfg["width"],dropout=cfg["dropout"],act=nn.LeakyReLU(.1))
    ae.load_state_dict(torch.load(pt,map_location="cpu",weights_only=True))
    ae.eval().requires_grad_(False)
    visible=g["x"][g["support"]].cpu()
    encoded=ae.encode(visible,g["local"].cpu())
    d=encoded.shape[1]
    mu=encoded.double().mean(0).float()
    scale=encoded.double().std(0).float().clamp_min(1e-6)
    targets=np.zeros((len(x),d),np.float32)
    targets[mask]=((encoded-mu)/scale).clamp(-10,10).numpy()
    lon=torch.arange(len(visible))
    isolated=ae.encode(visible,torch.stack((lon,lon)))
    z=np.zeros_like(targets)
    z[mask]=((isolated-mu)/scale).clamp(-10,10).numpy()
    mat=adjacency(e,len(x))
    hp=protocol["primary_ugr"]
    _,locally,alpha,count,var=references(mat,z,mask,hp["tau"],hp["lambda"],
                           protocol["agreement_diagnostic_gamma"])
    globally=np.broadcast_to(targets[mask].mean(0),targets.shape)
    norm=max(float(np.mean(np.var(z[mask],axis=0,dtype=np.float64))),1e-8)
    gap=((locally-globally)**2).mean(1)/norm
    alpha["ugr_agreement"]=alpha["ugr"]*np.exp(-protocol["agreement_diagnostic_gamma"]*gap)
    noise=var/count.clip(1)
    offset=np.maximum(0,gap-noise)
    alpha["offset_shrink"]=alpha["degree_only"]*np.divide(
        offset,offset+noise,out=np.zeros_like(offset),where=(offset+noise)>0)
    ae=ae.cuda()
    h=dict(mean=mu.cuda(),scale=scale.cuda())
    h["z"]=((ae.encode(g["x"],g["edges"])-h["mean"])/h["scale"]).clamp(-10,10).cpu().numpy()
    geom,geosha=prepare_geometry_state(x,e,a.assets,a.dataset)
    sc=Scorer(g,ae,h,geom,cfg["smoothing"])
    # A single global anchor is frozen for all detector comparisons.
    sc.add("global",globally.copy(),cfg["alpha"])
    for arm,w in alpha.items():
        if arm=="global_mean":
            continue
        ref=globally+w[:,None]*(locally-globally)
        sc.add(arm,ref,cfg["alpha"])
    a.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.output/"scores.npz",query=~mask,
                         **{k:v[~mask] for k,v in sc.scores.items()})
    write_json(a.output/"receipt.json",dict(dataset=a.dataset,seed=a.seed,labels_read=False,
        checkpoint_sha256=sha(pt),input_sha256=reg["input_sha256"],predictions_sha256=sha(a.output/"scores.npz"),
        protocol_sha256=sha(ROOT/"protocol.json"),reference_code_sha256=sha(ROOT/"ugr.py"),geometry_sha256=geosha,
        mean_ugr_weight=float(alpha["ugr"][~mask].mean()), seconds=time.monotonic()-began,
        gpu=torch.cuda.get_device_name(),peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))
    print(a.dataset,a.seed,"complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("seed",type=int)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    torch.set_num_threads(1)
    run(p.parse_args())
