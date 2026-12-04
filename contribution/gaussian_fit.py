"""Compare known Gaussian oracle transport with a matched finite velocity MLP."""

import argparse
from pathlib import Path
import time
import csv
import sys
import os
import json

import numpy as np
import torch

from spectrum import covariance, decompose, integrate, leading_rate, spectral_ratio

ROOT=Path(os.environ.get("DETECTOR_ROOT", Path(__file__).resolve().parents[1] / "detector"))
sys.path.insert(0,str(ROOT/"backbone"))
from fmgad.models.flow_matching import MLPFlowMatching


def run(seed,out):
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    torch.manual_seed(seed)
    g=torch.Generator(device="cuda").manual_seed(seed+889)
    lam=np.array([.04,.10,.25,.5,1.,1.5,2.,4.,10.,25.])
    variance=torch.from_numpy(lam).float().cuda()
    std=variance.sqrt()
    model=MLPFlowMatching(len(lam),dim_t=64).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4500,eta_min=.00015)
    for _ in range(4500):
        endpoint=torch.randn((512,len(lam)),generator=g,device="cuda")*std
        noise=torch.randn(endpoint.shape,generator=g,device="cuda")
        t=torch.rand((len(noise),1),generator=g,device="cuda")
        state=(1-t)*noise+t*endpoint
        h=model(state,t)
        loss=(h-(endpoint-noise)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        noise=torch.randn((8192,len(lam)),generator=g,device="cuda")
        target=(noise*std).cpu().numpy()
        target_cov=covariance(target)
        exact=covariance(target).diagonal()
        reference=integrate(model,noise,128,"rk4").cpu().numpy()
        check=integrate(model,noise,256,"rk4").cpu().numpy()
        ref_disagreement=float(np.mean((reference-check)**2)**.5)
        rows,parts=[],[]
        field_gap=check-target
        for k in (1,2,5,10,20,40,80,160):
            predicted=spectral_ratio(lam,k)
            def oracle(x,t):
                s=(1-t)**2+variance*t*t
                return x*(-(1-t)+variance*t)/s
            raw=integrate(oracle,noise,k).cpu().numpy()
            np.testing.assert_allclose(covariance(raw).diagonal()/exact,predicted,atol=1e-5,rtol=3e-5)
            learned=integrate(model,noise,k).cpu().numpy()
            for j, l in enumerate(lam):
                rows.append(dict(seed=seed,steps=k,eigenvalue=l,rate=leading_rate(l), oracle=predicted[j],
                                 mlp=covariance(learned).diagonal()[j]/exact[j],
                                 mlp_reference=covariance(check).diagonal()[j]/exact[j]))
            numerical=learned-check
            parts.append(dict(seed=seed,steps=k,**decompose(learned,check,target_cov),
                ideal_discrete_fro=np.linalg.norm(covariance(raw)-target_cov)/np.linalg.norm(target_cov),
                pointwise_total_mse=np.mean((learned-target)**2),pointwise_discrete_mse=np.mean(numerical**2),
                pointwise_field_endpoint_mse=np.mean(field_gap**2),pointwise_cross=2*np.mean(numerical*field_gap)))
    for file,items in (("spectra.csv",rows),("errors.csv",parts)):
        with (out/file).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=items[0].keys()); w.writeheader(); w.writerows(items)
    torch.save(model.state_dict(),out/"velocity.pt")
    (out/"receipt.json").write_text(json.dumps(dict(seed=seed,steps=4500,
        rk4_128_256_rmse=ref_disagreement,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        final_train_mse=float(loss.item()),seconds=time.monotonic()-started),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.seed,a.output)
