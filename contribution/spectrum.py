"""Finite-step Gaussian Euler formulas and solver error decomposition."""

import math

import numpy as np
import torch


def spectral_ratio(eigenvalues, steps):
    values=np.asarray(eigenvalues,dtype=np.float64)
    assert np.all(values>0) and steps>=1
    if steps==1:
        return np.zeros_like(values)
    t=np.linspace(0,1,steps+1)[:,None]
    theta=np.arctan2(t*np.sqrt(values)[None,:],1-t)
    return np.prod(np.cos(np.diff(theta,axis=0))**2,axis=0)


def leading_rate(values):
    a=np.sqrt(values)
    return 1+np.pi/4*(a+1/a)


@torch.no_grad()
def integrate(v, eps, steps, method="euler"):
    x=eps.clone()
    h=1/steps
    for k in range(steps):
        t=k*h
        u=v(x,t)
        if method=="rk4":
            a=v(x+h*u/2,t+h/2)
            b=v(x+h*a/2,t+h/2)
            c=v(x+h*b,t+h)
            u=(u+2*a+2*b+c)/6
        x=x+h*u
    return x


def covariance(x):
    x=np.asarray(x,dtype=np.float64)
    z=x-x.mean(0)
    return z.T@z/len(z)


def decompose(actual, reference, target_cov):
    c0,c1=covariance(actual),covariance(reference)
    numeric=c0-c1
    endpoint=c1-target_cov
    overall=c0-target_cov
    norm=max(np.linalg.norm(target_cov),1e-15)
    step=np.linalg.norm(numeric)/norm
    continuous=np.linalg.norm(endpoint)/norm
    total=np.linalg.norm(overall)/norm
    cross=2*np.sum(numeric*endpoint)/norm**2
    assert math.isclose(total**2,step**2+continuous**2+cross,rel_tol=1e-11,abs_tol=1e-13)
    return dict(total_fro=total,discrete_fro=step,field_fro=continuous,cross_fro_squared=cross)
