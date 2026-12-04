"""Numerical tests for the three theoretical propositions."""

import csv

import numpy as np
from scipy.special import ndtr

from stats import ROOT


def pair_prob(a, eta, sigma):
    p=ndtr(np.sqrt(2)*(1-2*eta)*a/sigma)
    q=ndtr(np.sqrt(2)*a/sigma)
    return p*q+(1-p)*(1-q)


def proposition_a(n=350_000):
    rng=np.random.default_rng(590334)
    e_a,e_n = rng.normal(size=(2,n))
    c_a,c_n = rng.choice([-1,1],size=(2,n))
    rows=[]
    for ratio in (.5,1.,2.):
        a=-ratio*c_a+e_a
        b=ratio*c_n+e_n
        global_auc=float((abs(a)>abs(b)).mean())
        for eta in (0.,.1,.25,.4,.5,.65):
            w=(1-2*eta)*ratio
            observed=float((abs(a-w*c_a)>abs(b-w*c_n)).mean())
            truth=float(pair_prob(ratio,eta,1.))
            assert abs(observed-truth)<.005 and abs(global_auc-.5)<.005
            rows.append(dict(a_over_sigma=ratio,eta=eta,conditional_auc=observed,
                             exact_auc=truth,global_auc=global_auc))
    return rows


def proposition_b(n=300_000):
    rng=np.random.default_rng(74211)
    scales=np.array([.5,1.,1.5])
    deltas=np.array([1.,.8,0.])
    direction=deltas/np.linalg.norm(deltas)
    z_a=rng.normal(size=(n,3))*scales+deltas
    z_n=rng.normal(size=(n,3))*scales
    rows=[]
    for metric in ("euclidean","mahalanobis"):
        factor=np.ones(3) if metric=="euclidean" else scales**-1
        weighted_a,weighted_n=z_a*factor,z_n*factor
        oracle=(weighted_a**2).sum(1)-(weighted_n**2).sum(1)
        radius=np.quantile(np.maximum(np.linalg.norm(weighted_a,axis=1),np.linalg.norm(weighted_n,axis=1)),.99)
        tail=float(np.mean(np.maximum(np.linalg.norm(weighted_a,axis=1),np.linalg.norm(weighted_n,axis=1))>radius))
        for magnitude in (0.,.05,.15,.35,.55, .7):
            error=magnitude*direction
            actual=(((z_a-error)*factor)**2).sum(1)-(((z_n-error)*factor)**2).sum(1)
            pred=float(np.sum((deltas*factor)**2-2*deltas*error*factor**2))
            assert abs(actual.mean()-pred)<.03
            ep=np.linalg.norm(error*factor)
            margin=4*radius*ep+2*ep**2
            swaps=float(np.mean((actual>0)!=(oracle>0)))
            bound=min(1.,float((np.abs(oracle)<=margin).mean())+tail)
            assert swaps<=bound+1e-12
            rows.append(dict(metric=metric,reference_offset=magnitude,
                             expected_margin=pred,observed_margin=float(actual.mean()),
                             auc=float((actual>0).mean()),oracle_auc=float((oracle>0).mean()),
                             pair_flips=swaps,margin_bound=bound))
    return rows


def proposition_c():
    rng=np.random.default_rng(33191)
    e=rng.normal(size=(150_000,3))
    rows=[]
    for c,variances in enumerate(([.05,1.,8.],[.25,2.,12.])):
        s=np.array(variances)
        m=np.array([-1.,.5,2.])*(1 if c else -1)
        for steps in (1,2,5,20,100):
            t=np.linspace(0,1,steps+1)
            y=e.copy()
            for now in t[:-1]:
                drift=(-(1-now)+now*s)/((1-now)**2+now**2*s)
                y+=(m+(y-now*m)*drift)/steps
            theta=np.arctan2(t[:,None]*s**.5, (1-t)[:,None])
            exact=np.prod(np.cos(np.diff(theta,axis=0))**2,axis=0)
            ratio=y.var(0)/s
            np.testing.assert_allclose(y.mean(0), m, atol=.025)
            np.testing.assert_allclose(ratio,exact,atol=.015)
            for dim,v in enumerate(s):
                rows.append(dict(context=c,steps=steps,eigenvalue=v,exact_ratio=exact[dim],
                                 observed_ratio=ratio[dim]))
    return rows


def main():
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    for name,rows in (("A",proposition_a()),("B",proposition_b()),("C",proposition_c())):
        with (out/f"theory_{name}.csv").open("w",newline="",encoding="utf8") as fp:
            writer=csv.DictWriter(fp,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(name,len(rows),"checks passed")


if __name__=="__main__":
    main()
