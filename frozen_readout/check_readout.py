"""Check analytic Gaussian direction, dimensional averaging, and tied ranks."""
import torch

from common import digest_array, full_noise, np, protocol, rank01, shuffle_indices, write_json, ROOT
from denoising import aggregate, posterior_from_y, predict_gaussian


def main():
    cfg, lock = protocol()
    z = torch.tensor([[.8,-.2,1.4],[-.5,.7,2.2],[.1,.2,.3]],dtype=torch.float64)
    mu = torch.tensor([[.2,.3,-.4],[1.1,-.1,.3],[.4,-.2,1.1]],dtype=torch.float64)
    scale = torch.tensor([[.6,2.,1.],[1.,.8,1.4],[.3,2.5,.8]],dtype=torch.float64)
    correlation = torch.tensor([[1.,.31,-.34],[.31,1.,.1],[-.34,.1,1.]],dtype=torch.float64)
    sigma = scale.unsqueeze(-1)*correlation*scale.unsqueeze(-2)
    noise = torch.from_numpy(full_noise(z.shape,cfg["noise_seeds"])).double()
    ident = torch.eye(3,dtype=torch.float64)
    maximum=0.
    gold=[]
    for t in cfg["times"]:
        probe=[]
        basis, rotation = torch.linalg.eigh(sigma)
        shrink=(t*basis)/(t*t*basis+(1-t)**2)
        bl=t*t*sigma+(1-t)**2*ident
        for e in noise:
            y=t*z+(1-t)*e
            whitened=torch.linalg.solve(bl,(y-t*mu).unsqueeze(-1))
            velocity=mu+((t*sigma-(1-t)*ident) @ whitened).squeeze(-1)
            equivalent=y+(1-t)*velocity
            analytic=posterior_from_y(y,t,mu,sigma)
            eig=((rotation.transpose(-1,-2)@(y-t*mu).unsqueeze(-1)).squeeze(-1))*shrink
            spectral=mu+(rotation@eig.unsqueeze(-1)).squeeze(-1)
            maximum=max(maximum,float((analytic-equivalent).abs().max()),float((analytic-spectral).abs().max()))
            probe.append((z-spectral).square().sum(1).numpy()/3)
        gold.append(probe)
    results, decomposition=aggregate(predict_gaussian(mu,scale,correlation),z,noise,cfg["times"],2)
    np.testing.assert_allclose(results["t_noise_mse"],gold,atol=1e-13,rtol=1e-13)
    np.testing.assert_allclose(results["direct"],np.sum(gold,axis=(0,1))/12,atol=1e-13)
    assert maximum<1e-12 and decomposition<1e-12
    np.testing.assert_array_equal(rank01(np.ones(4)),np.full(4,.5))
    np.testing.assert_array_equal(rank01(np.ones(1)),np.zeros(1))
    np.testing.assert_array_equal(rank01(np.array([3,1,1,3])),np.array([5,1,1,5])/6)
    mask=np.array([False,True,False,False,True,True,False])
    ids=shuffle_indices(mask,42)
    assert np.array_equal(np.sort(ids),np.flatnonzero(~mask))
    payload=dict(passed=True,protocol_sha256=lock,independent_analytic_matches=12,
                 max_posterior_difference=maximum,max_variance_identity_error=decomposition,
                 normalization="independent sum divided by T=3, M=4 and d=3",
                 rank_checks="average ties; 0.5 for constant n>1; 0 for singleton",
                 masked_permutation_sha256=digest_array(ids),scoring_labels_opened=False,
                 torch=torch.__version__,numpy=np.__version__)
    write_json(ROOT/"math_validation.json",payload)
    print(payload,flush=True)


if __name__=="__main__":
    main()
