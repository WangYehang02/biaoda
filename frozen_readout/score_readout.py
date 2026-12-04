"""Score frozen P3 queries. This process never opens label arrays."""
import argparse
import ast
import inspect
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.covariance import empirical_covariance
from torch import nn

from common import digest_array, full_noise, protocol, rank01, read_json, sha, shuffle_indices, write_json
from denoising import aggregate, predict_flow, predict_gaussian, predict_mlp


def compare(name, current, archived, tolerance, exact_geometry=False, diagnostic=False, rank_check=True,
            enforce_fixed_rank=True):
    # q/s/latent are continuous-valued scores. The discrete o readout uses
    # the registered rank checks and the separately verified anchor state.
    numeric = np.isclose(current,archived,rtol=tolerance["q_s_rtol"],atol=tolerance["q_s_atol"])
    if not exact_geometry and not diagnostic:
        np.testing.assert_allclose(current, archived, rtol=tolerance["q_s_rtol"],
                                   atol=tolerance["q_s_atol"], err_msg=name)
    a, b = rank01(np.asarray(current)), rank01(np.asarray(archived))
    max_rank = float(np.max(np.abs(a-b)))
    similarity = 1. if np.array_equal(a,b) else float(spearmanr(a,b).statistic)
    if rank_check:
        assert similarity >= tolerance["rank_min_spearman"],(name, similarity)
    fixed_rank_pass = max_rank <= tolerance["o_fixed_max_rank_difference"] if exact_geometry else None
    if exact_geometry and enforce_fixed_rank:
        assert fixed_rank_pass, (name, max_rank)
    return dict(max_abs=float(np.max(np.abs(np.asarray(current,dtype=float)-archived))),
                elements_outside_q_s_tolerance=int((~numeric).sum()),
                max_rank_delta=max_rank, spearman=similarity, fixed_rank_gate_pass=fixed_rank_pass,
                exact=bool(np.array_equal(current,archived)))


def load_velocity(original, state, d, c, width):
    model = original.Velocity(d,c,width)
    model.load_state_dict(state,strict=True)
    return model.cuda().eval().requires_grad_(False)


def mlp_constructor(real):
    # The upstream constructor is nested inside fit_mlp. Execute its lone
    # model expression without calling any of the surrounding training code.
    parsed = ast.parse(inspect.getsource(real.fit_mlp))
    definition, = parsed.body
    assignment, = [a for a in definition.body if isinstance(a,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=="model" for t in a.targets)]
    return compile(ast.Expression(body=assignment.value), inspect.getfile(real.fit_mlp), "eval")


@torch.no_grad()
def mlp_forward(constructor, state, context, target):
    data = torch.as_tensor(context,device="cuda")
    model = eval(constructor, {"nn":nn,"data":data,"target":target})
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False)
    return torch.cat([model(chunk) for chunk in data.split(8192)]).cpu().numpy()


def gaussian_parameters(constructor, mean_weights, variance_weights, context, target, support, shrinkage):
    mu = np.clip(mlp_forward(constructor,mean_weights,context,target),-10,10)
    log_var = mlp_forward(constructor,variance_weights,context,target)
    residual = target-mu
    var = np.exp(log_var.clip(-5,5)).astype(np.float64)
    var *= (residual[support]**2/var[support]).mean(0).clip(.1,30.)
    var = .7*var + .3*(residual[support]**2).mean(0)
    scale = np.sqrt(var.clip(.025,100.))
    # Same OAS estimator as the archive. No Gaussian network is refit.
    standardized = residual[support]/scale[support]
    empirical = empirical_covariance(standardized)
    d = empirical.shape[0]
    mu_oas = np.trace(empirical)/d
    alpha = np.mean(empirical**2)
    denominator = (len(standardized)+1)*(alpha-mu_oas**2/d)
    check = 1. if denominator==0 else min((alpha+mu_oas**2)/denominator,1.)
    assert math.isclose(check,shrinkage,rel_tol=2e-5,abs_tol=1e-7),(check,shrinkage)
    shrunk = (1-shrinkage)*empirical + shrinkage*mu_oas*np.eye(d)
    sd = np.sqrt(np.diag(shrunk)).clip(1e-6)
    correlation = shrunk/(sd[:,None]*sd[None,:]) + 1e-5*np.eye(d)
    factor = np.linalg.cholesky(correlation)
    return mu,scale,correlation,factor,dict(recorded_oas=float(shrinkage),reconstructed_oas=float(check),
                                           scale_sha256=digest_array(scale), correlation_sha256=digest_array(correlation),
                                           mean_sha256=digest_array(mu))


def gaussian_nll(z, mu, scale, factor):
    residual = ((z-mu)/scale)
    whitened = np.linalg.solve(factor,residual.T).T
    # P2 used this relative density, omitting constants independent of node.
    return np.mean(whitened**2+2*np.log(scale),axis=1)


def same_head(new, old, enforce_numeric):
    deltas={}
    for key in ("reference_type","decision","flipped","degree_agreement","feature_weight","agreement","model_weight"):
        if key not in new or key not in old:
            assert key not in new and key not in old,key
        elif isinstance(old[key],float):
            deltas[key]=abs(new[key]-old[key])
            if enforce_numeric:
                assert deltas[key]<=2e-6,(key,new[key],old[key])
        else:
            assert new[key]==old[key],(key,new[key],old[key])
    return deltas


def sourced_records(args, original, cfg, locked, reg):
    source = args.runs/f"{args.graph}_s{args.seed}"
    files = {r:source/r for r in (
        "p1/ae.pt","p1/receipt.json","p2/receipt.json","p2/condition_weights.pt",
        "p2/scores.npz","p3/receipt.json","p3/models.pt","p3/scores.npz")}
    if args.stage=="historical":
        files = {k:v for k,v in files.items() if not k.startswith("p2/") or v.is_file()}
    hashes = {k:sha(v) for k,v in files.items()}
    r1,r3 = [read_json(files[f"p{s}/receipt.json"]) for s in (1,3)]
    assert hashes["p1/receipt.json"] == r3["p1_receipt_sha256"]
    assert hashes["p3/models.pt"] == r3["models_sha256"]
    assert hashes["p3/scores.npz"] == r3["predictions_sha256"]
    assert sha(args.p3_code/"p3_real.py") == r3["runner_sha256"]
    assert sha(args.p3_code/"p3_flow.py") == r3["flow_code_sha256"]
    assert sha(args.p3_code/"p3_protocol.json") == r3["protocol_sha256"]
    assert r1["config_sha256"] == sha(args.p3_code/"real_config.json")
    assert r3["geometry_anchor"] == r3["scoring_heads"]["global"]
    r2 = read_json(files["p2/receipt.json"]) if "p2/receipt.json" in files else None
    if r2 is not None:
        assert hashes["p2/scores.npz"] == r2["predictions_sha256"]
        assert hashes["p2/condition_weights.pt"] == r2["condition_weights_sha256"]
        assert sha(args.p3_code/"real.py") == r2["runner_sha256"]
        assert sha(args.p3_code/"protocol.json") == r2["protocol_sha256"]
    for record in [r for r in (r1,r2,r3) if r is not None]:
        assert (record["dataset"],record["seed"],record["input_sha256"],
                record["ae_sha256"],record["labels_read"]) == (
                    args.graph,args.seed,reg["input_sha256"],hashes["p1/ae.pt"],False)
    if args.assets_audit and args.stage=="development":
        inventory = read_json(args.assets_audit)
        assert inventory["readout_protocol_sha256"] == locked
        assert hashes == inventory["groups"][f"{args.graph}_s{args.seed}"]["asset_hashes"]
    return files,hashes,r1,r2,r3


def prepare(args, real, original, cfg, input_file, config, ae_file, r3, restore_p2):
    from sparse_execution import install
    with np.load(input_file,allow_pickle=False) as f:
        assert set(f.files)=={"x","edge_index"}
        x,edges=f["x"],f["edge_index"]
    graph = real.assemble_graph(x,edges,args.seed)
    mask = graph["mask"]
    expected = np.zeros(len(mask),bool)
    expected[np.random.default_rng(cfg["split_seed"]).permutation(len(mask))[
        :round(cfg["support_fraction"]*len(mask))]] = True
    np.testing.assert_array_equal(mask,expected)
    ae = real.fit_or_read_ae(graph,config,ae_file,"p3")
    geometry, geo_hash=real.prepare_geometry_state(x,edges,args.assets,args.graph)
    assert r3["geometry_sha256"]==geo_hash
    support_ae = real.GraphAE(x.shape[1],config["width"],dropout=config["dropout"],act=nn.LeakyReLU(.1))
    support_ae.load_state_dict(torch.load(ae_file,map_location="cpu",weights_only=True),strict=True)
    support_ae.eval().requires_grad_(False)
    a = real.adjacency(edges,len(x))
    local_edges = graph["local"].cpu()
    # P2 used stock PyG propagation; P3 installed the CSR variant. Use the
    # former when reconstructing the P2 reference likelihood and its moments.
    p2_coords = None
    if restore_p2:
        p2_coords=real.build_context(graph["x"][graph["support"]].cpu(),local_edges,mask,support_ae,a)
        with torch.no_grad():
            enc=ae.encode(graph["x"],graph["edges"])
            p2_coords["z"]=((enc-p2_coords["mean"].cuda())/p2_coords["scale"].cuda()).clamp(-10,10).cpu().numpy()
    install()
    h = real.build_context(graph["x"][graph["support"]].cpu(),local_edges,mask,support_ae,a)
    query = ~graph["support"]
    before = graph["x"][query].clone()
    graph["x"][query] = torch.flip(before,dims=(1,))+.37
    check = real.build_context(graph["x"][graph["support"]].cpu(),local_edges,mask,support_ae,a)
    graph["x"][query] = before
    delta = max(float(np.max(np.abs(check["context"][k]-v))) for k,v in h["context"].items())
    train_delta = float(np.max(np.abs(check["train_z"]-h["train_z"])))
    assert delta==train_delta==0
    assert torch.equal(graph["x"][query],before)
    h["mean"],h["scale"] = h["mean"].cuda(),h["scale"].cuda()
    with torch.no_grad():
        encoded = ae.encode(graph["x"],graph["edges"])
        h["z"] = ((encoded-h["mean"])/h["scale"]).clamp(-10,10).cpu().numpy()
    # The upstream helper reserves a leakage-control slot. Keep that arm out
    # and never pass the observed query latent vector into any control context.
    contexts = original.build_arms(h["context"],np.zeros_like(h["z"]),h["train_z"],mask,args.seed)
    del contexts["leak_positive_control"]
    return graph,ae,geometry,a,h,contexts,geo_hash,delta,train_delta,p2_coords


def score(args):
    start=time.monotonic()
    cfg, locked = protocol()
    assert args.seed in cfg["training_seeds"]
    if args.stage=="development":
        assert args.graph in cfg["development"]
    else:
        go=read_json(args.history_lock)
        assert go["readout_protocol_sha256"]==locked and go["candidate"] and args.graph in cfg["history_if_go"]
    sys.path.insert(0,str(args.p3_code))
    os.environ["FMGAD_ZERO_NORM_SUBGRADIENT"]="1"
    import real
    import p3_flow
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    original=read_json(args.p3_code/"p3_protocol.json")
    reg=next(g for g in read_json(args.assets/"manifest.json")["graphs"] if g["id"]==args.graph)
    input_file=args.assets/f"inputs/{args.graph}.npz"
    assert sha(input_file)==reg["input_sha256"]
    files, hashes, r1, r2, r3=sourced_records(args,original,cfg,locked,reg)
    raw_conf=read_json(args.p3_code/"real_config.json")
    config=dict(raw_conf["ae"],**raw_conf["by_graph"].get(args.graph,{}))
    graph,ae,geom,a,h,contexts,geom_hash,delta,train_delta,p2_coords=prepare(
        args,real,p3_flow,cfg,input_file,config,files["p1/ae.pt"],r3,restore_p2=r2 is not None)
    mask=graph["mask"]
    z_full=h["z"]
    target=h["train_z"]
    query_index=np.flatnonzero(~mask).astype("<i8")
    shuffled_index=shuffle_indices(mask,args.seed)
    assert np.array_equal(np.sort(shuffled_index),query_index)
    assert np.array_equal(contexts["combined"][shuffled_index],
                          p3_flow.permute_partitions(contexts["combined"],mask,73351+args.seed)[~mask])
    not_packed=[k for k in ("combined","combined_residual") if not np.all(contexts[k][:,-z_full.shape[1]:]==0)]
    assert not not_packed
    archive=torch.load(files["p3/models.pt"],map_location="cpu",weights_only=True)
    p2_weights=torch.load(files["p2/condition_weights.pt"],map_location="cpu",weights_only=True) if r2 is not None else {}
    ctor=mlp_constructor(real)
    mlp_c=np.clip(mlp_forward(ctor,archive["mlp_combined"],h["context"]["combined"],target),-10,10)
    g_cr=gaussian_parameters(ctor,archive["gauss_mean"],archive["gauss_variance"],h["context"]["combined_residual"],
                             target,mask,r3["gaussian_oas_shrinkage"])
    g_c,g_c_legacy=None,None
    if r2 is not None:
        g_c_legacy=gaussian_parameters(ctor,p2_weights["combined"],p2_weights["variance_combined"],
                          p2_coords["context"]["combined"],p2_coords["train_z"],mask,
                          r2["calibration"]["combined"]["covariance_shrinkage"])
        # Every new probe uses exactly the P3 target and permitted C. Restore
        # the fixed P2 recipe on these support coordinates, without refitting.
        g_c=gaussian_parameters(ctor,p2_weights["combined"],p2_weights["variance_combined"],h["context"]["combined"],
                                target,mask,r2["calibration"]["combined"]["covariance_shrinkage"])
    artifact=dict(query_indices=query_index,query_mask=~mask,shuffle_query_source=shuffled_index)
    parity={}
    with np.load(files["p3/scores.npz"],allow_pickle=False) as old:
        np.testing.assert_array_equal(old["query_mask"],~mask)
        assert (int(mask.sum()),len(query_index))==(r1["support_count"],r1["query_count"])
        score_engine=real.Scorer(graph,ae,h,geom,config["smoothing"])
        score_engine.anchor=r3["geometry_anchor"]
        global_center=np.broadcast_to(h["global_z"],z_full.shape).copy()
        community,_=real.community_reference(a,target,mask,h["global_z"])
        for name, value in (("global",global_center),("community",community),("mlp_combined",mlp_c)):
            score_engine.add(name,value,config["alpha"])
        head_deltas=same_head(score_engine.diagnostics["global"],r3["geometry_anchor"],
                              enforce_numeric=args.audit_only)
        for name in cfg["parity"]["required_deterministic_paths"]:
            for key in ("q","s","geometry_fixed","latent"):
                path=f"{name}/{key}"
                parity[path]=compare(path,score_engine.scores[path][~mask],old[path],cfg["parity"],
                                     key=="geometry_fixed",diagnostic=key=="latent",rank_check=key!="latent",
                                     enforce_fixed_rank=args.audit_only)
        for arm in ["global","community","mlp_combined"]+[f"combined_k20-{s}" for s in original["inference_seeds"]]+[
            f"gauss_full_combined_residual-{s}" for s in original["inference_seeds"]]:
            for key in ("q","s","geometry_fixed","latent"):
                artifact[f"old/{arm}/{key}"]=old[f"{arm}/{key}"].copy()
        # Replay one old noise through the reconstructed CR Gaussian to check
        # its deterministic calibration matches the archive independently.
        legacy_seed=original["inference_seeds"][0]
        old_e=np.random.default_rng(legacy_seed).standard_normal(z_full.shape).astype(np.float32)
        legacy_cr=(g_cr[0]+(old_e@g_cr[3].T)*g_cr[1]).clip(-10,10).astype(np.float32)
        parity["archived_Gaussian_CR_latent"]=compare("archived_Gaussian_CR_latent",
              ((z_full-legacy_cr)**2).mean(1)[~mask],old[f"gauss_full_combined_residual-{legacy_seed}/latent"],
              cfg["parity"],diagnostic=True,rank_check=False)
    nll_cr=gaussian_nll(z_full,*g_cr[:2],g_cr[3])
    artifact["diagnostic/Gaussian_CR_nll"]=nll_cr[~mask]
    if g_c is not None:
        nll=gaussian_nll(p2_coords["z"],*g_c_legacy[:2],g_c_legacy[3])
        with np.load(files["p2/scores.npz"],allow_pickle=False) as p2_archive:
            np.testing.assert_array_equal(p2_archive["query_mask"],~mask)
            ref=p2_archive["gauss_full_combined/density"]
            # Historical PyG scatter rounding is amplified by the whitened NLL.
            # Report it as a diagnostic and use the exact archived NLL for evaluation.
            parity["archived_Gaussian_C_nll"]=compare("archived_Gaussian_C_nll",nll[~mask],ref[~mask],
                                                    cfg["parity"],diagnostic=True,rank_check=False)
            artifact["diagnostic/Gaussian_C_nll"]=ref[~mask].copy()
            artifact["diagnostic/Gaussian_C_legacy_latent"]=p2_archive["gauss_full_combined-1729/latent"][~mask].copy()
    out=args.output/f"{args.graph}_s{args.seed}"
    out.mkdir(parents=True,exist_ok=False)
    def store(obj, path):
        with path.open("xb") as stream:
            np.savez_compressed(stream,**obj)
        return sha(path)
    if args.audit_only:
        write_json(out/"parity.json",dict(graph=args.graph,seed=args.seed,source_hashes=hashes,parity=parity,
             original_head=r3["geometry_anchor"],reconstructed_head=score_engine.diagnostics["global"],
             head_replay_deltas=head_deltas,labels_read=False))
        print(f"{args.graph}/{args.seed} replay passed",flush=True)
        return
    del score_engine
    noise=full_noise(z_full.shape,cfg["noise_seeds"])
    z_tensor=torch.from_numpy(z_full[~mask]).cuda()
    query_noise=noise[:,~mask,:].copy()
    noise_tensor=torch.from_numpy(query_noise).cuda()
    base=rank01(artifact["old/global/geometry_fixed"])
    models={}
    c_width=contexts["combined"].shape[1]
    for name,key in (("CFM_C","combined"),("CFM_CR","combined_residual"),
                     ("CFM_U","unconditional"),("CFM_SHUFFLED_TRAIN","shuffled_train")):
        models[name]=load_velocity(p3_flow,archive[key],z_full.shape[1],c_width,original["network"]["width"])
        assert sum(p.numel() for p in models[name].parameters()) == r3["fits"][key]["parameters"]
    predictors={}
    for name,key in (("CFM_C","combined"),("CFM_CR","combined_residual"),
                     ("CFM_U","unconditional"),("CFM_SHUFFLED_TRAIN","shuffled_train")):
        predictors[name]=predict_flow(models[name],torch.from_numpy(contexts[key][~mask]).cuda())
        if name in ("CFM_C","CFM_CR"):
            predictors[name+"_SHUFFLE"]=predict_flow(models[name],torch.from_numpy(contexts[key][shuffled_index]).cuda())
    for name,gaussian in (("Gaussian_C",g_c),("Gaussian_CR",g_cr)):
        if gaussian is not None:
            mu,scale,corr,_,_=gaussian
            for label,idx in ((name,query_index),(name+"_SHUFFLE",shuffled_index)):
                predictors[label]=predict_gaussian(*(torch.from_numpy(v).to(device="cuda",dtype=torch.float64)
                                                     for v in (mu[idx],scale[idx],corr)))
    mlps={"MLP_C":mlp_c}
    if r2 is not None:
        mlps["MLP_CR"]=np.clip(mlp_forward(ctor,p2_weights["combined_residual"],h["context"]["combined_residual"],target),-10,10)
    for name,mean in mlps.items():
        for label,idx in ((name,query_index),(name+"_SHUFFLE",shuffled_index)):
            predictors[label]=predict_mlp(torch.from_numpy(mean[idx]).cuda())
    selected=set(predictors)
    if args.stage=="historical":
        selected &= set(read_json(args.history_lock)["arms"])
    errors={}
    beta=cfg["fusion"]["beta"]
    for method,predictor in predictors.items():
        if method not in selected:
            continue
        diag,errors[method]=aggregate(predictor,z_tensor,noise_tensor,cfg["times"],args.batch)
        for key,value in diag.items():
            artifact[f"{method}/{key}"]=value
        artifact[f"{method}/fused"]=(1-beta)*base+beta*rank01(diag["direct"])
    artifact["old/global/rank01"]=base
    artifact["target_z"]=z_full[~mask].copy()
    artifact["times"]=np.asarray(cfg["times"],dtype=np.float64)
    artifact["noise_seeds"]=np.asarray(cfg["noise_seeds"],dtype=np.int64)
    scan=store(artifact,out/"predictions.npz")
    assert max(errors.values())<1e-10
    write_json(out/"receipt.json",dict(graph=args.graph,seed=args.seed,stage=args.stage,labels_read=False,
              readout_protocol_sha256=locked, asset_hashes=hashes,input_sha256=reg["input_sha256"],
              query_indices_sha256=digest_array(query_index),query_mask_sha256=digest_array(~mask),
              shuffle_sha256=digest_array(shuffled_index),fixed_anchor=r3["geometry_anchor"],
              frozen_reference_geometry_sha=geom_hash, parity=parity,
              adaptive_global_head_replay_deltas=head_deltas,
              rank_gate_scope="fixed geometry rank displacement enforced during strict per-graph smoke; only measured in extra runs. Archived original o is used in fusion.",
              variance_decomposition_max_abs=errors,compared_arms=sorted(selected),
              missing_arms=sorted(set(read_json(args.history_lock)["arms"])-selected) if args.stage=="historical" else [],
              legal_context_change_max=delta,support_target_change_max=train_delta,
              legacy_p2_p3_query_z_max_abs=float(np.max(np.abs(p2_coords["z"][~mask]-z_full[~mask]))) if r2 is not None else None,
              legacy_p2_p3_C_max_abs=float(np.max(np.abs(p2_coords["context"]["combined"]-h["context"]["combined"]))) if r2 is not None else None,
              context_C_sha256=digest_array(contexts["combined"]),context_CR_sha256=digest_array(contexts["combined_residual"]),
              R_support_sha256=digest_array(h["context"]["combined_residual"][:,h["context"]["combined"].shape[1]:]),
              support_z_sha256=digest_array(target[mask]),query_z_sha256=digest_array(z_full[~mask]),
              full_noise_sha256=[digest_array(n) for n in noise],
              query_noise_sha256=[digest_array(n) for n in query_noise],
              numpy_rng="PCG64 cast float64 to float32; full z shape, then archived mask",
              node_count=len(mask),support_count=int(mask.sum()),query_count=len(query_index),width=z_full.shape[1],
              oas_C=g_c[-1] if g_c is not None else None,oas_CR=g_cr[-1],
              output_sha256=scan, scorer_sha256=sha(__file__),
              denoising_sha256=sha(Path(__file__).with_name("denoising.py")),
              seconds=time.monotonic()-start,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,batch=args.batch,
              environment=dict(host=platform.node(),torch=torch.__version__,numpy=np.__version__,
                 python=platform.python_version(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                 visible=os.environ.get("CUDA_VISIBLE_DEVICES"),matmul_precision=torch.get_float32_matmul_precision())))
    print(f"{args.graph}/{args.seed} {len(selected)} arms, {time.monotonic()-start:.2f}s, {out}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph")
    parser.add_argument("seed",type=int)
    for flag in ("assets","runs","p3-code","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--assets-audit",type=Path)
    parser.add_argument("--stage",choices=("development","historical"),default="development")
    parser.add_argument("--history-lock",type=Path)
    parser.add_argument("--batch",type=int,default=512)
    parser.add_argument("--audit-only",action="store_true")
    score(parser.parse_args())
