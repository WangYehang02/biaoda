"""Inductive-support graph context study. This module accepts no label path."""

import argparse
import os
from pathlib import Path
import platform
import sys
import time

import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.covariance import OAS
import torch
from torch import nn

from scoring import fixed_head, midrank
from stats import ROOT, read_json, sha, write_json


RELEASE = Path(os.environ.get("DETECTOR_ROOT", ROOT.parent/"detector"))
sys.path[:0] = [str(RELEASE/"backbone"), str(RELEASE/"backbone/external/code")]
from fmgad.geometry_polarity import GeometryState, prepare_geometry, score_geometry
from fmgad.graph_ops import smooth_scores_by_graph
from fmgad.models.autoencoder import GraphAE
from sparse_structure import StructureTarget, reconstruction_score


def assemble_graph(x, edge, seed):
    n = len(x)
    # This split is stable across the five AE runs and independent of labels.
    ordering = np.random.default_rng(73641).permutation(n)
    mask = np.zeros(n,bool)
    mask[ordering[:round(.58*n)]] = True
    ids = np.full(n,-1)
    ids[mask] = np.arange(mask.sum())
    both = mask[edge].all(0)
    d = torch.device("cuda")
    data = torch.as_tensor(x, device=d,dtype=torch.float32)
    full = torch.as_tensor(edge, device=d,dtype=torch.long)
    local = torch.as_tensor(ids[edge[:,both]], device=d,dtype=torch.long)
    support = torch.as_tensor(mask,device=d)
    return dict(x=data, edges=full, local=local, support=support, mask=mask, seed=seed)


def fit_or_read_ae(g, cfg, checkpoint, stage):
    torch.manual_seed(g["seed"])
    torch.cuda.manual_seed_all(g["seed"])
    ae = GraphAE(g["x"].shape[1],cfg["width"],dropout=cfg["dropout"],act=nn.LeakyReLU(.1)).cuda()
    if stage == "p1":
        x, edge = g["x"][g["support"]], g["local"]
        target = StructureTarget(edge,len(x))
        optim = torch.optim.Adam(ae.parameters(),lr=cfg["lr"],weight_decay=.01)
        ae.train()
        for _ in range(cfg["updates"]):
            h = ae.encode(x,edge)
            loss = reconstruction_score(ae,x,h,edge,target,cfg["alpha"]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ae.parameters(),1.)
            optim.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("AE last loss")
        torch.save(ae.state_dict(),checkpoint)
    else:
        ae.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    return ae.eval().requires_grad_(False)


def adjacency(edge, n):
    src,dst=edge
    use=src!=dst
    A=sparse.csr_matrix((np.ones(use.sum(),np.float32),(dst[use],src[use])),shape=(n,n))
    A.data.fill(1.)
    return A


def neighborhood(A, features, train, fallback, hops):
    weight=train.astype(np.float32)
    filtered=features*weight[:,None]
    summed=A@filtered
    denom=A@weight
    if hops==2:
        # Remove every A^2 diagonal contribution without materializing dense two-hop edges.
        closed=np.asarray(A.multiply(A.T).sum(axis=1)).ravel()
        summed=(A@summed)-closed[:,None]*filtered
        denom=(A@denom)-closed*weight
    assert np.all(denom >= 0)
    return np.divide(summed,denom[:,None],out=np.broadcast_to(fallback,summed.shape).copy(),
                     where=denom[:,None]>0),denom


def community_reference(A, node_features, mask, fallback):
    G=nx.from_scipy_sparse_array(A.maximum(A.T))
    groups=nx.community.louvain_communities(G,seed=620,resolution=1.)
    result=np.broadcast_to(fallback,node_features.shape).copy()
    for members in groups:
        ids=np.fromiter(members,dtype=int)
        support=ids[mask[ids]]
        if not len(support):
            continue
        total=node_features[support].sum(0)
        result[ids]=total/len(support)
        result[support]=(total-node_features[support])/(len(support)-1) if len(support)>1 else fallback
    return result,len(groups)


@torch.no_grad()
def build_context(x_support, local_edges, mask, ae_cpu, A):
    # Context is computed from the explicit support slice. CPU scatter avoids
    # unrelated CUDA accumulation noise in the exact invariance audit.
    h_support=ae_cpu.encode(x_support,local_edges)
    mean=h_support.double().mean(0).float()
    scale=h_support.double().std(0).float().clamp_min(1e-6)
    train_z=(h_support-mean).div(scale).clamp(-10,10)
    support_z=np.zeros((len(mask),h_support.shape[1]),np.float32)
    support_z[mask]=train_z.numpy()
    global_z=support_z[mask].mean(0)
    # The messages used for contexts are a pointwise encoding of support attributes.
    # No upstream message can carry a queried node's attribute back into its reference.
    isolated=torch.stack((torch.arange(len(x_support)),)*2)
    pointwise=ae_cpu.encode(x_support,isolated)
    pointwise=(pointwise-mean).div(scale).clamp(-10,10)
    pointwise_full=np.zeros_like(support_z)
    pointwise_full[mask]=pointwise.numpy()
    first,count1=neighborhood(A,pointwise_full,mask,global_z,1)
    second,count2=neighborhood(A,pointwise_full,mask,global_z,2)
    gen=torch.Generator().manual_seed(1693)
    width=x_support.shape[1]
    proj=torch.randn((width,min(16,width)),generator=gen)
    raw=(x_support@proj)/width**.5
    raw_center=raw.mean(0)
    raw=(raw-raw_center)/raw.std(0).clamp_min(1e-6)
    raw_full=np.zeros((len(mask),raw.shape[1]),np.float32)
    raw_full[mask]=raw.clamp(-10,10).numpy()
    r1,_=neighborhood(A,raw_full,mask,np.zeros(raw.shape[1],np.float32),1)
    r2,_=neighborhood(A,raw_full,mask,np.zeros(raw.shape[1],np.float32),2)
    m2,_=neighborhood(A,pointwise_full**2,mask,global_z**2,1)
    dispersion=np.maximum(m2-first**2,0)**.5
    deg=np.asarray(A.sum(axis=1)).ravel()
    out=np.asarray(A.sum(axis=0)).ravel()
    role=np.log1p(np.stack((deg,out,count1,count2),axis=1)).astype(np.float32)
    role_center=role[mask].mean(0)
    role=(role-role_center)/role[mask].std(0).clip(1e-6)
    n1=np.c_[first,np.log1p(count1)].astype(np.float32)
    n2=np.c_[second,np.log1p(count2)].astype(np.float32)
    attrs=np.c_[r1,r2].astype(np.float32)
    full=np.c_[n1,n2,role,attrs]
    # The extra residual describes only dispersion/contrast of the support neighborhood.
    # It is never the graph residual of the target node's own h.
    residual=np.c_[first-second,dispersion]
    context=dict(hop1=n1,hop2=n2,role=role,attributes=attrs,combined=full,
                 combined_residual=np.c_[full,residual])
    return dict(train_z=support_z,global_z=global_z,first=first, second=second,
                context=context,mean=mean,scale=scale)


def prepare_geometry_state(x,edge,base,graph):
    p=base/"fmgad/protocol.json"
    frozen=read_json(p)["graphs"].get(graph)
    path=base/"fmgad/geometry"/f"{graph}.npz"
    if frozen is None or not path.is_file():
        return prepare_geometry(x,edge),None
    assert sha(path)==frozen["geometry_sha256"]
    degree=np.bincount(edge[1,edge[0]!=edge[1]],minlength=len(x))
    with np.load(path,allow_pickle=False) as z:
        geom=GeometryState(z["reference"],degree,midrank(degree),frozen["geometry"],z["feature"])
    return geom,sha(path)


class Scorer:
    def __init__(self,g,ae,h,geom,smooth):
        self.g,self.ae,self.h,self.geom,self.smooth=g,ae,h,geom,smooth
        self.struct=StructureTarget(g["edges"],len(g["x"]))
        self.scores={}
        self.diagnostics={}
        self.timings={}
        self.anchor=None

    @torch.no_grad()
    def add(self,name,latent,alpha):
        began=time.monotonic()
        g=self.g
        z=torch.as_tensor(latent,device=g["x"].device,dtype=g["x"].dtype)
        H=z*self.h["scale"]+self.h["mean"]
        q=reconstruction_score(self.ae,g["x"],H,g["edges"],self.struct,alpha)
        s=smooth_scores_by_graph(q,g["edges"],self.smooth,q.device).cpu().numpy()
        o,head=score_geometry(s,self.geom)
        if self.anchor is None:
            assert name=="global"
            self.anchor=head
        fixed=fixed_head(s,self.geom.reference,self.geom.degree_rank,self.geom.feature_anchor,self.anchor)
        latent_score=np.mean((self.h["z"]-latent)**2,axis=1)
        for layer,values in (("q",q.cpu().numpy()),("s",s),("geometry_fixed",fixed),
                             ("geometry_adaptive",o),("latent",latent_score)):
            assert np.isfinite(values).all(),(name,layer)
            self.scores[f"{name}/{layer}"]=values
        self.diagnostics[name]=head
        self.timings[name]=time.monotonic()-began


def ridge(context,target,mask):
    A=context.astype(np.float64)
    X=A[mask]
    y=target[mask]
    center=X.mean(0)
    X=X-center
    pred=y.mean(0)+(A-center)@np.linalg.solve(X.T@X+.02*len(X)*np.eye(X.shape[1]),X.T@(y-y.mean(0)))
    return pred.astype(np.float32)


def fit_mlp(features,target,mask,seed,variance=False):
    data=torch.as_tensor(features,device="cuda",dtype=torch.float32)
    target=torch.as_tensor(target,device="cuda",dtype=torch.float32)
    indices=torch.as_tensor(np.flatnonzero(mask),device="cuda")
    torch.manual_seed(seed)
    gen=torch.Generator(device="cuda").manual_seed(300911+seed)
    model=nn.Sequential(nn.Linear(data.shape[1],96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                        nn.Linear(96,target.shape[1])).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    for _ in range(160 if not variance else 100):
        batch=indices if len(indices)<=2048 else indices[torch.randint(len(indices),(2048,),device="cuda",generator=gen)]
        out=model(data[batch])
        loss=(out-target[batch]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
    with torch.no_grad():
        pred=torch.cat([model(chunk) for chunk in data.split(8192)]).cpu().numpy()
    return pred,{key:val.detach().cpu() for key,val in model.state_dict().items()}


def gaussians(context,mean,target,mask,seed):
    residual=target-mean
    truth=np.log(np.clip(residual**2,.025,250.))
    logvar,weights=fit_mlp(context,truth,mask,seed+9000,variance=True)
    var=np.exp(logvar.clip(-5,5)).astype(np.float64)
    # Log-square regression estimates a geometric moment. Train-only scale calibration
    # and 30 percent diagonal shrinkage keep small-support scales from degenerating.
    var *= (residual[mask]**2/var[mask]).mean(0).clip(.1,30.)
    var=.7*var+.3*(residual[mask]**2).mean(0)
    scale=np.sqrt(var.clip(.025,100.))
    standardized=residual[mask]/scale[mask]
    covariance=OAS().fit(standardized)
    inv=np.sqrt(np.diag(covariance.covariance_)).clip(1e-6)
    corr=covariance.covariance_/inv[:,None]/inv[None,:]
    factor=np.linalg.cholesky(corr+1e-5*np.eye(len(corr)))
    return scale,factor,weights,float(covariance.shrinkage_)


def save_weights(folder,weights):
    path=folder/"condition_weights.pt"
    torch.save(weights,path)
    return sha(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("p1","p2"))
    p.add_argument("dataset")
    p.add_argument("seed",type=int)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    os.environ["FMGAD_ZERO_NORM_SUBGRADIENT"]="1"
    base=args.assets
    reg=next(k for k in read_json(base/"manifest.json")["graphs"] if k["id"]==args.dataset)
    file=base/"inputs"/f"{args.dataset}.npz"
    assert sha(file)==reg["input_sha256"]
    with np.load(file,allow_pickle=False) as f:
        assert set(f.files)=={"x","edge_index"}
        x,edge=f["x"],f["edge_index"]
    assert x.shape==(reg["nodes"],reg["features"])
    cfg=read_json(ROOT/"real_config.json")
    config=dict(cfg["ae"],**cfg["by_graph"].get(args.dataset,{}))
    pt=args.output/"p1"/"ae.pt"
    dest=args.output/args.stage
    dest.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic()
    g=assemble_graph(x,edge,args.seed)
    if args.stage=="p2":
        parent=read_json(pt.parent/"receipt.json")
        assert sha(pt)==parent["ae_sha256"] and not parent["labels_read"]
    ae=fit_or_read_ae(g,config,pt,args.stage)
    geom,geo_sha=prepare_geometry_state(x,edge,base,args.dataset)
    A=adjacency(edge,len(x))
    mask=g["mask"]
    ae_cpu=GraphAE(x.shape[1],config["width"],dropout=config["dropout"],act=nn.LeakyReLU(.1))
    ae_cpu.load_state_dict(torch.load(pt,map_location="cpu",weights_only=True))
    ae_cpu.eval().requires_grad_(False)
    local=g["local"].cpu()
    h=build_context(g["x"][g["support"]].cpu(),local,mask,ae_cpu,A)
    if args.stage=="p1":
        # Test that replacing all held-out raw attributes has no effect on the
        # reference pipeline even through multi-hop context computations.
        changed=(~g["support"]).nonzero().flatten()
        old=g["x"][changed].clone()
        g["x"][changed]=torch.flip(old,dims=(1,))+.37
        test=build_context(g["x"][g["support"]].cpu(),local,mask,ae_cpu,A)
        g["x"][changed]=old
        leak=max(float(np.max(np.abs(h["context"][c]-test["context"][c]))) for c in h["context"])
        train_difference=float(np.max(np.abs(h["train_z"]-test["train_z"])))
        assert leak==0 and train_difference==0,(leak,train_difference)
    else:
        leak,train_difference=parent["perturbation_context_max"],parent["perturbation_support_target_max"]
    del ae_cpu
    h["mean"],h["scale"]=h["mean"].cuda(),h["scale"].cuda()
    with torch.no_grad():
        encoded=ae.encode(g["x"],g["edges"])
        h["z"]=((encoded-h["mean"])/h["scale"]).clamp(-10,10).cpu().numpy()
    sc=Scorer(g,ae,h,geom,config["smoothing"])
    center=np.broadcast_to(h["global_z"],shape=h["z"].shape).copy()
    sc.add("global",center,config["alpha"])
    refs=dict(global_mean=center)
    community,count=community_reference(A,h["train_z"],mask,h["global_z"])
    geometry=dict(support=mask,community_group_count=count,query_count=int((~mask).sum()))
    variants=dict(community=community,neighbor1=h["first"],neighbor2=h["second"])
    rng=np.random.default_rng(52912)
    shuffled=community.copy()
    for group in (mask,~mask):
        idx=np.flatnonzero(group)
        shuffled[idx]=community[rng.permutation(idx)]
    variants["shuffled_context"]=shuffled
    for key,ref in variants.items():
        sc.add(key,ref,config["alpha"])
        refs[key]=ref
    weight_sha=None
    calibration={}
    if args.stage=="p2":
        target=h["train_z"]
        fitted={}
        weights={}
        for name,context in h["context"].items():
            sc.add("ridge_"+name,ridge(context,target,mask).clip(-10,10),config["alpha"])
            mu,weights[name]=fit_mlp(context,target,mask,args.seed)
            fitted[name]=mu.clip(-10,10)
            sc.add("mlp_"+name,fitted[name],config["alpha"])
        for name in ("combined","combined_residual"):
            context=h["context"][name]
            mu=fitted[name]
            scale,factor,weights["variance_"+name],shr=gaussians(context,mu,target,mask,args.seed)
            precision=np.linalg.inv(factor).T
            whitened=((h["z"]-mu)/scale)@precision
            sc.scores[f"gauss_full_{name}/density"]=np.mean(whitened**2+2*np.log(scale),axis=1)
            sc.scores[f"gauss_diag_{name}/density"]=np.mean(((h["z"]-mu)/scale)**2+2*np.log(scale),axis=1)
            calibration[name]=dict(covariance_shrinkage=shr,
                                   scale_median=float(np.median(scale)),
                                   query_crosscov_error=float(np.linalg.norm(np.cov(((h["z"]-mu)/scale)[~mask],rowvar=False)-factor@factor.T,ord="fro")))
            for infer in read_json(ROOT/"protocol.json")["inference_seeds"]:
                eps=np.random.default_rng(infer).normal(size=mu.shape)
                sc.add(f"gauss_diag_{name}-{infer}",(mu+eps*scale).clip(-10,10).astype(np.float32),config["alpha"])
                sc.add(f"gauss_full_{name}-{infer}",(mu+(eps@factor.T)*scale).clip(-10,10).astype(np.float32),config["alpha"])
        weight_sha=save_weights(dest,weights)
    for name,reference in refs.items():
        calibration[name]=dict(query_mse=float(np.mean((h["z"][~mask]-reference[~mask])**2)),
                               reference_variance=float(reference[~mask].var(0).mean()))
    with (dest/"scores.npz").open("xb") as stream:
        np.savez_compressed(stream, **sc.scores, query_mask=~mask)
    write_json(dest/"receipt.json",dict(dataset=args.dataset,seed=args.seed,stage=args.stage,
               labels_read=False,input_sha256=sha(file),ae_sha256=sha(pt),cfg=config,
               config_sha256=sha(ROOT/"real_config.json"),protocol_sha256=sha(ROOT/"protocol.json"),
               scoring_code_sha256=sha(ROOT/"scoring.py"),runner_sha256=sha(Path(__file__)),
               predictions_sha256=sha(dest/"scores.npz"),geometry_sha256=geo_sha,
               context_version="support-only CPU context, pointwise AE messages, two-hop diagonal removed",
               perturbation_context_max=leak,perturbation_support_target_max=train_difference,
               condition_weights_sha256=weight_sha,geometry_summary=sc.anchor,
               head_diagnostics=sc.diagnostics,calibration=calibration,
               arm_runtime_seconds=sc.timings,seconds=time.monotonic()-begin,
               peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
               support_count=int(mask.sum()),query_count=geometry["query_count"],communities=count,
               environment=dict(torch=torch.__version__,numpy=np.__version__,networkx=nx.__version__,
               python=platform.python_version(),host=platform.node(),gpu=torch.cuda.get_device_name())))
    print(args.stage,args.dataset,args.seed,"complete",round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    main()
