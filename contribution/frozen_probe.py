"""Evaluate numerical integration and decoder-to-head stability on registered frozen checkpoints."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch_geometric.nn.conv.gcn_conv import gcn_norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
from reference import setup, parser, noise_for
from spectrum import covariance, decompose, integrate, spectral_ratio
from ranking import geometry_radius


def propagation(radius,decoder,edge):
    # LeakyReLU/ReLU are non-expansive and residual affine biases cancel.
    for conv in decoder.convs:
        ij,w=gcn_norm(edge,None,len(radius),conv.improved,conv.add_self_loops,conv.flow,radius.dtype)
        src,dst=ij if conv.flow=="source_to_target" else ij.flip(0)
        row=radius.new_zeros(len(radius))
        row.index_add_(0,dst,w.abs()*radius[src])
        radius=row*torch.linalg.matrix_norm(conv.lin.weight.double(),ord=2)
    return radius


def smooth_radius(err,edge,alpha):
    if alpha <= 0 or edge.numel() == 0:
        return err.clone()
    a,b=edge
    s=torch.zeros_like(err)
    d=torch.zeros_like(err)
    s.index_add_(0,b,err[a])
    d.index_add_(0,b,torch.ones_like(err[a]))
    return (1-alpha)*err+alpha*s/d.clamp_min(1.)


@torch.no_grad()
def audit(runtime,target,hidden,mu,scale,network,source,args):
    g=runtime["graph"]
    ae=runtime["model"].ae
    z=target[:,:hidden.shape[1]].contiguous()
    d=z.shape[1]
    mu,scale=mu[:,:d],scale[:,:d]
    n=len(z)
    e=noise_for(target,1729)[:,:d].contiguous()
    ref_noise=e[:min(4096,n)]
    def vf(x,t): return network(x,x.new_full((len(x),),t))
    R=integrate(vf,ref_noise,128,"rk4").cpu().numpy()
    R2=integrate(vf,ref_noise,256,"rk4").cpu().numpy()
    target_cov=covariance(z.cpu().numpy())
    lam,V=np.linalg.eigh(target_cov)
    positive=np.maximum(lam,1e-10)
    e_np=ref_noise.cpu().numpy()
    denom=positive*np.var(e_np@V,axis=0)
    parts,spectrum=[],[]
    generated={}
    for k in (1,2,5,10,20,40,80):
        noise=e if k in (1,5,20) else ref_noise
        f=torch.cat([integrate(vf,block,k) for block in noise.split(4096)])
        if k in (1,5,20):
            generated[k]=f
        value=f[:len(ref_noise)].cpu().numpy()
        parts.append(dict(steps=k,**decompose(value,R2,target_cov),
                          paired_step_rmse=float(np.mean((value-R2)**2)**.5)))
        lr=spectral_ratio(positive,k)
        for i,v in enumerate(lam):
            spectrum.append(dict(steps=k,index=i,eigenvalue=float(v),gaussian_surrogate_ratio=float(lr[i]),
                mlp_ratio=float(np.var(value@V[:,i])/denom[i]),
                rk4_ratio=float(np.var(R2@V[:,i])/denom[i])))
    source.update(rk4_128_256_rmse=float(np.mean((R-R2)**2)**.5),decomposition=parts,spectra=spectrum)
    edge=g.edge_index
    alpha=runtime["cfg"]["inference"]["score_smoothing_alpha"]
    weight=runtime["model"].ae_alpha
    geom=runtime["geometry"]
    assert not ae.struct_decoder.sigmoid_s
    center=z.mean(0).expand_as(z)
    latent=lambda a:(a.double()*scale+mu).float().contiguous()
    U=latent(center)
    us=ae.struct_decoder.nn(U,edge)
    spectral=torch.linalg.matrix_norm(us.double(),ord=2)
    q0=runtime["decode"](U).cpu().numpy().astype(np.float64)
    smooth=lambda q: runtime["smooth"](torch.as_tensor(q,dtype=torch.float32,device=edge.device),edge,alpha,edge.device).cpu().numpy().astype(np.float64)
    s0=smooth(q0)
    score0,head0=runtime["geometry_score"](s0,geom)
    arrays={"q0":q0,"s0":s0,"o0":score0,"reference":geom.reference,"degree":geom.degree_rank}
    source["head"]=head0
    source["comparisons"]={}
    comparisons={"flow1":generated[1],"flow5":generated[5],"flow20":generated[20]}
    for a in (.0001,.001,.01,.1):
        comparisons[f"interpolate-{a:g}"]=center+a*(generated[1]-center)
    for name,v in comparisons.items():
        vv=latent(v)
        d0=(U.double()-vv.double()).norm(dim=1)
        attr=propagation(d0,ae.attr_decoder,edge)
        struct=propagation(d0,ae.struct_decoder.nn,edge)
        struct_l2=struct.norm()
        eps_q=(weight*attr+(1-weight)*(struct*spectral+us.double().norm(dim=1)*struct_l2+struct*struct_l2))
        q=runtime["decode"](vv).cpu().numpy().astype(np.float64)
        s=smooth(q)
        o,head=runtime["geometry_score"](s,geom)
        slack_q=2e-6*np.maximum(1.,np.abs(q0))
        eps_q=eps_q.cpu().numpy()+slack_q
        assert np.max(np.abs(q-q0)-eps_q)<=0.
        budgets={"decoder":eps_q,"observed_q":np.abs(q-q0)}
        guards={}
        for mode,eps in budgets.items():
            es=smooth_radius(torch.as_tensor(eps,device=edge.device),edge,alpha).cpu().numpy()
            es+=2e-6*np.maximum(1.,np.abs(s0))
            assert np.max(np.abs(s-s0)-es)<=0
            eo,flags=geometry_radius(s0,es,geom.reference,geom.degree_rank,head0)
            assert np.max(np.abs(o-score0)-eo)<=1e-7,(args.dataset,args.seed,name,mode,flags)
            arrays[f"{name}/{mode}/q"]=eps
            arrays[f"{name}/{mode}/s"]=es
            arrays[f"{name}/{mode}/o"]=eo
            guards[mode]=flags
        for stage,values in (("q",q),("s",s),("o",o)):
            arrays[f"{name}/{stage}"]=values
        source["comparisons"][name]=dict(actual_flip=head["flipped"],actual_decision=head["decision"],
            active_feature=head["feature_weight"]>0,guards=guards,latent_rms=float(d0.square().mean().sqrt()),
            max_q_bound=float(eps_q.max()),max_q_observed=float(np.max(np.abs(q-q0))))
    receipt=json.dumps(source,allow_nan=False,indent=2,default=lambda value:value.item())
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/"scores.npz",**arrays)
    (args.output/"receipt.json").write_text(receipt,encoding="utf8")
    print(args.dataset,args.seed,"complete",flush=True)


if __name__=="__main__":
    args=parser().parse_args()
    audit(*setup(args),args)
