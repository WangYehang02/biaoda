"""No-train support-only graph references on frozen input coordinates."""

import numpy as np
from scipy import sparse


def adjacency(edge,n):
    src,dst=np.asarray(edge)
    live=src!=dst
    a=sparse.csr_matrix((np.ones(live.sum(),np.float32),(dst[live].astype(np.int32),src[live].astype(np.int32))),
                        shape=(n,n))
    a.data.fill(1.)
    return a


def split(n,seed,frac=.58):
    # Bernoulli split makes repeated sample membership stable under batching.
    mask=np.random.default_rng(73641+seed).random(n)<frac
    assert 0<mask.sum()<n
    return mask


def coordinates(x,mask):
    n,d=x.shape
    target_dim=min(d,32)
    R=None if d<=target_dim else (np.random.default_rng(28946).standard_normal((d,target_dim))/target_dim**.5).astype(np.float32)
    mean=np.zeros(d,np.float64)
    square=np.zeros_like(mean)
    for j in range(0,n,32768 if d<64 else 2048):
        stop=j+(32768 if d<64 else 2048)
        visible=np.asarray(x[j:stop][mask[j:stop]],dtype=np.float64)
        mean+=visible.sum(0)
        square+=(visible*visible).sum(0)
    mean/=mask.sum()
    std=np.sqrt(np.maximum(square/mask.sum()-mean**2,1e-12)).astype(np.float32)
    mean=mean.astype(np.float32)
    output=np.empty((n,target_dim),np.float32)
    for j in range(0,n,65536 if d<64 else 2048):
        stop=j+(65536 if d<64 else 2048)
        val=np.asarray(x[j:stop],dtype=np.float32)
        t=np.arcsinh(np.clip((val-mean)/std,-20,20))
        output[j:stop]=t if R is None else t@R
    return output


def references(A,z,support,tau=4.,lamb=.75,gamma=.25):
    mass=support.astype(np.float32)
    count=A@mass
    m=z[support].mean(0,dtype=np.float64).astype(np.float32)
    g=np.broadcast_to(m,z.shape).copy()
    # Leave-one-out global reference for support calibration. Local excludes self via adjacency().
    g[support]=m+(m-z[support])/(support.sum()-1)
    visible=z*mass[:,None]
    by_row=(visible**2).mean(1)
    local_sum=A@visible
    local=np.divide(local_sum,count[:,None],out=g.copy(),where=count[:,None]>0)
    mean_squares=np.divide(A@by_row,count,out=np.zeros_like(count),where=count>0)
    dispersion=np.maximum(mean_squares-(local**2).mean(1),0)
    scale=float(np.mean(np.var(z[support],axis=0,dtype=np.float64)))
    scale=max(scale,1e-8)
    v=dispersion/scale
    gap=((local-g)**2).mean(1)/scale
    a=count/(count+tau)
    adaptive=a*np.exp(-lamb*v)
    sampling_var=v/count.clip(1)
    offset=np.maximum(0,gap-sampling_var)
    empirical_bayes=a*np.divide(offset,offset+sampling_var,out=np.zeros_like(offset),where=(offset+sampling_var)>0)
    coefficients=dict(global_mean=np.zeros_like(a),local_mean=(count>0).astype(np.float32),
        fixed_half=.5*(count>0),degree_only=a,ugr=adaptive,ugr_agreement=adaptive*np.exp(-gamma*gap),
        offset_shrink=empirical_bayes)
    return g,local,coefficients,count,v


def predict(A,z,support,params):
    g,local,alphas,count,v=references(A,z,support,params["tau"],params["lambda"],params["gamma"])
    # Score one arm at a time. The unobserved query never enters its predictors.
    delta=local-g
    deviation=z-g
    scores={}
    for name,a in alphas.items():
        scores[name]=((deviation-a[:,None]*delta)**2).mean(1)
    return scores,alphas["ugr"],count,v
