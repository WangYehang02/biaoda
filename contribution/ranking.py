"""Interval propagation through the released FMGAD geometry head."""

import numpy as np
from scipy.stats import rankdata


def midrank(x):
    return (rankdata(x)-1)/max(len(x)-1,1)


def corr(a,b):
    a,b=a-a.mean(),b-b.mean()
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/norm,-1,1)) if norm else 0.


def rank_radius(values, radius):
    low,high=values-radius,values+radius
    below=np.searchsorted(np.sort(high),low,side="left")
    above=len(low)-np.searchsorted(np.sort(low),high,side="right")
    return (len(low)-1-below-above)/max(1,len(low)-1)


def corr_radius(base,radius,anchor):
    if np.ptp(anchor)==0:
        return 0.
    length=np.linalg.norm(base-base.mean())
    return min(2.,2*np.linalg.norm(radius)/length) if length else 2.


def tie_block_limit(score,radius):
    low,high=score-radius,score+radius
    return int(np.max(np.searchsorted(np.sort(low),low,"right")-
                      np.searchsorted(np.sort(high),low,"left")))


def tie_aware_corr_radius(base,radius,anchor,block):
    old=corr_radius(base,radius,anchor)
    n=len(base)
    if n<2 or block>=n or np.ptp(anchor)==0:
        return old
    centered=anchor-anchor.mean()
    r0=np.linalg.norm(base-base.mean())
    r_hi=np.sqrt(n*(n*n-1)/12)/(n-1)
    r_lo=np.sqrt(n*(n*n-block*block)/12)/(n-1)
    nr=abs(corr(base,anchor))*max(abs(r_hi-r0),abs(r_lo-r0))
    dot=np.abs(centered)@radius/np.linalg.norm(centered)
    return min(old,float((dot+nr)/r_lo))


def geometry_radius(raw, radius, reference, degree, diagnostic, tie_bound=False):
    """Return an absolute radius for final scores and sufficient guard flags."""
    r=midrank(raw)
    r_bound=rank_radius(raw,radius)
    n=len(r)
    nonconstant=bool(np.max(raw-radius)>np.min(raw+radius))
    if np.ptp(reference)==0:
        return r_bound,dict(fallback_stable=nonconstant,flip_stable=True,refinement_stable=True,rho_bound=0.)
    if tie_bound:
        block=tie_block_limit(raw,radius)
        D=tie_aware_corr_radius(r,r_bound,reference,block)
    else:
        D=corr_radius(r,r_bound,reference)
    threshold=-.1 if diagnostic["reference_type"]=="angular" else np.sqrt(.5)
    rho=diagnostic["agreement"]
    flip_stable=nonconstant and abs(rho-threshold)>D
    refinement_stable=True
    state=dict(fallback_stable=nonconstant,flip_stable=flip_stable,
               refinement_stable=refinement_stable,rho_bound=D)
    if not flip_stable:
        return np.ones(n),state
    if diagnostic["reference_type"]=="angular":
        return .5*r_bound,state
    oriented=1-r if diagnostic["flipped"] else r
    eta=diagnostic["degree_agreement"]
    D_eta=(tie_aware_corr_radius(oriented,r_bound,degree,block) if tie_bound
           else corr_radius(oriented,r_bound,degree))
    weight=eta**2
    oriented_degree=1-degree if eta<0 else degree
    v=(oriented+.05*reference+weight*oriented_degree)/(1.05+weight)
    v_bound=np.minimum(1.,(r_bound+2*D_eta)/1.05)
    gate=(diagnostic["graph_predictability"]>diagnostic["predictability_cutoff"])
    a=max(0.,2*diagnostic["radial_share"]-1) if gate else 0.
    if a==0:
        return v_bound,state
    beta=diagnostic["feature_weight"]
    if not (beta>0 and abs(rho)+D<1.):
        state["refinement_stable"]=False
        return np.ones(n),state
    return np.minimum(1.,(1-beta)*rank_radius(v,v_bound)+2*a*D),state


def pair_radius(score, radius, labels):
    a,n=labels==1,labels==0
    low,high=score-radius,score+radius
    below=np.searchsorted(np.sort(high[n]),low[a],side="left")
    above=n.sum()-np.searchsorted(np.sort(low[n]),high[a],side="right")
    return float(1-(below+above).sum()/(a.sum()*n.sum()))


def pair_change(a,b,y):
    p,n=np.flatnonzero(y==1),np.flatnonzero(y==0)
    changed=0
    for ix in np.array_split(p,max(1,int(np.ceil(len(p)/128)))):
        margin_a=a[ix,None]-a[n][None,:]
        margin_b=b[ix,None]-b[n][None,:]
        changed+=np.count_nonzero(np.sign(margin_a)!=np.sign(margin_b))
    return float(changed/(len(p)*len(n)))
