"""Numerical checks for the leading spectrum coefficient and real head jumps."""

from pathlib import Path
import itertools
import sys

import numpy as np
from scipy.integrate import quad

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/"followup_study"),str(ROOT.parent/"detector/backbone")]
from stats import write_json
from ranking import corr, geometry_radius, midrank
from spectrum import leading_rate, spectral_ratio
from fmgad.geometry_polarity import GeometryState, score_geometry


def spectrum_checks():
    output=[]
    for value in (.01,.04,.25,.5,1.,2.,4.,25.,100.):
        x=np.array([value])
        rate=float(leading_rate(x)[0])
        calc=quad(lambda t:value/((1-t)**2+value*t*t)**2,0,1)[0]
        assert abs(rate-calc)<1e-11
        for k in (2,5,20,160,2048):
            predicted=float(spectral_ratio(x,k)[0])
            assert abs(predicted-spectral_ratio(1/x,k)[0])<2e-11
            assert predicted<=np.cos(np.pi/(2*k))**(2*k)+2e-12
            if k==2048:
                assert abs((-k*np.log(predicted))/rate-1)<8e-6
            output.append(dict(eigenvalue=value,k=k,retained_ratio=predicted,leading_rate=rate,k_log_error=-k*np.log(predicted)))
    return output


def branch_jump(kind):
    n=8
    p=np.linspace(0,1,n)
    threshold=-.1 if kind=="angular" else np.sqrt(.5)
    state=GeometryState(p,np.zeros(n),np.full(n,.5),
        dict(reference_type=kind,graph_predictability=.1,predictability_cutoff=.2,radial_share=.6),p)
    for order in itertools.permutations(range(n)):
        r=np.asarray(order,dtype=np.float64)
        rho=corr(r,p)
        for j in range(n-1):
            low,high=np.flatnonzero(r==j)[0],np.flatnonzero(r==j+1)[0]
            x=r.copy()
            x[low],x[high]=j+.5-1e-10,j+.5+1e-10
            y=x.copy()
            y[low],y[high]=x[high],x[low]
            rho1=corr(midrank(y),p)
            if not ((rho<threshold<rho1) or (rho1<threshold<rho)):
                continue
            a,d=score_geometry(x,state)
            b,d2=score_geometry(y,state)
            assert d["flipped"]!=d2["flipped"]
            budget,flags=geometry_radius(x,np.abs(x-y),p,state.degree_rank,d)
            assert not flags["flip_stable"]
            assert np.max(np.abs(a-b))>.3
            return dict(branch=kind,rho_before=d["agreement"],rho_after=d2["agreement"],
                input_inf=float(np.max(np.abs(x-y))),output_inf=float(np.max(np.abs(a-b))),
                raw_before=x.tolist(),raw_after=y.tolist(),score_before=a.tolist(),score_after=b.tolist())
    raise AssertionError("No branch fixture located")


if __name__=="__main__":
    value=dict(spectrum=spectrum_checks(),branch_jumps=[branch_jump(kind) for kind in ("angular","magnitude")])
    write_json(ROOT/"results"/"math_checks.json",value)
    print([(r["branch"],r["input_inf"],r["output_inf"]) for r in value["branch_jumps"]])
