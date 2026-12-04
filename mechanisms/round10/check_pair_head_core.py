"""Pure synthetic R10 own QA; never opens scientific inputs or labels."""
import argparse
import copy
import hashlib
import itertools
import json
import pathlib
import platform
import sys
import time
from fractions import Fraction
import numpy as np
import scipy
from scipy.stats import rankdata
import pair_head_core as core


def rational_moments(x,y=None):
    a=[Fraction(float(v)) for v in x]
    b=a if y is None else [Fraction(float(v)) for v in y]
    ma,mb=sum(a)/len(a),sum(b)/len(b)
    cov=sum((u-ma)*(v-mb) for u,v in zip(a,b))/(len(a)-1)
    return float(ma),float(cov)


def manual_rank(x):
    if len(x)<2:return np.full(len(x),.5)
    return (rankdata(np.asarray(x,dtype=np.float64),method='average')-1)/(len(x)-1)


def manual_head(raw,geo,head,w):
    r=manual_rank(raw)
    if head['decision']=='reference_fallback':return geo['reference'].copy()
    if head['decision']=='raw_fallback':return r
    a=head['reference_type']=='angular'
    z=(manual_rank(-raw.astype(np.float64)) if a else 1-r) if head['flipped'] else r
    if a:return .5*z+.5*geo['reference']
    degree=1-geo['degree_rank'] if head['degree_agreement']<0 else geo['degree_rank']
    q=(z+.05*geo['reference']+w*degree)/(1.05+w)
    return (1-head['feature_weight'])*manual_rank(q)+head['feature_weight']*geo['feature_anchor'] if head['feature_weight']>0 else q


def fixture(n=9):
    rng=np.random.Generator(np.random.PCG64(6021003))
    p=rng.normal(size=(16,n)).astype(np.float32)+3
    m=(rng.normal(size=(16,n))*.3+2).astype(np.float32)
    pairs=np.asarray(list(itertools.combinations(range(n),2)),dtype=np.int64).reshape(-1,2)
    geo={'reference':np.linspace(.1,.9,n),'degree_rank':np.linspace(.9,.1,n),'feature_anchor':np.linspace(.8,.2,n)}
    heads=[dict(decision='flip',flipped=True,reference_type='magnitude',degree_agreement=-.4,feature_weight=.3),
           dict(decision='flip',flipped=True,reference_type='angular',feature_weight=0.),
           dict(decision='reference_fallback',flipped=False,reference_type='magnitude',feature_weight=0.),
           dict(decision='raw_fallback',flipped=False,reference_type='magnitude',feature_weight=0.)]
    weights=[float(-.4)**2,None,None,None]
    raw={core.ARMS[0]:p.reshape(4,4,n)[:,0].copy(),
         core.ARMS[1]:(p.reshape(4,4,n).mean(axis=1,dtype=np.float64)+.1),
         core.ARMS[2]:((p.astype(float)+m.astype(float)).reshape(4,4,n).mean(axis=1)/2)}
    hs={a:copy.deepcopy(heads) for a in core.ARMS};ws={a:list(weights) for a in core.ARMS}
    # Exchange actually different frozen continuous coefficients in candidate 1.
    hs[core.ARMS[1]][0]['feature_weight']=.7
    score={a:np.stack([manual_head(raw[a][r],geo,hs[a][r],ws[a][r]) for r in range(4)]) for a in core.ARMS}
    fixed={a:np.stack([manual_head(raw[a][r],geo,heads[0],weights[0]) for r in range(4)]) for a in core.ARMS}
    return p,m,pairs,raw,score,fixed,hs,ws,geo


def run():
    checks=[]
    def passed(name):checks.append(name)
    def raises(fn,name):
        try:fn()
        except (ValueError,TypeError,FloatingPointError):passed(name);return
        raise AssertionError('Expected rejection: '+name)
    inputs=fixture()
    p,m,pairs,*_=inputs
    a=core.parity_statistics(p,m,pairs,1)
    for chunk in (3,8192):
        b=core.parity_statistics(p,m,pairs,chunk)
        assert a['arrays'].keys()==b['arrays'].keys()
        assert all(x.dtype==b['arrays'][k].dtype and x.tobytes()==b['arrays'][k].tobytes() for k,x in a['arrays'].items())
    passed('pair_chunk_bitwise_1_3_8192')
    # Exact rational centered moments of the represented float64 observations.
    for i in range(p.shape[1]):
        mean,cov=rational_moments(p[:,i],m[:,i])
        assert abs(a['arrays']['node/parity/positive_mean'][i]-mean)<=a['arrays']['node/parity/mean_error_budget'][i]
        assert abs(a['arrays']['node/parity/cov_positive_negative'][i]-cov)<=a['arrays']['node/parity/moment_error_budget'][i]
    for k,(i,j) in enumerate(pairs):
        dp=p[:,i].astype(float)-p[:,j];dm=m[:,i].astype(float)-m[:,j]
        mean,cov=rational_moments(dp,dm)
        assert abs(a['arrays']['pair/parity/positive_mean'][k]-mean)<=a['arrays']['pair/parity/mean_error_budget'][k]
        assert abs(a['arrays']['pair/parity/cov_positive_negative'][k]-cov)<=a['arrays']['pair/parity/moment_error_budget'][k]
    passed('Fraction_exact_node_and_pair_centered_moments')
    assert np.any(a['arrays']['pair/parity/cov_even_odd']!=0)
    passed('finite_even_odd_covariance_retained')
    # Common odd noise: marginal variance improves, pair variance doubles.
    even=np.tile(np.array([-1.,-1.,1.,1.]),4)
    odd=np.tile(np.array([-1.,1.,-1.,1.]),4)*2
    pp=np.stack((4+even+odd,4-even+odd),axis=1)
    mm=np.stack((4+even-odd,4-even-odd),axis=1)
    ex=core.parity_statistics(pp,mm,np.array([[0,1]],dtype=np.int64))['arrays']
    assert np.all(ex['node/parity/anti8_plugin']<ex['node/parity/iid8_plugin'])
    assert ex['pair/parity/anti8_plugin'][0]==2*ex['pair/parity/iid8_plugin'][0]
    assert ex['pair/parity/both_nodes_negative_pair_positive'][0]
    assert ex['pair/parity/odd_variance'][0]==0
    passed('shared_odd_cancellation_counterexample')
    for mode in ('odd','even'):
        pp=np.stack((even,odd),axis=1)
        mm=-pp if mode=='odd' else pp
        ex=core.parity_statistics(pp,mm,np.array([[0,1]],dtype=np.int64))['arrays']
        factor=0 if mode=='odd' else 2
        assert ex['pair/parity/anti8_plugin'][0]==factor*ex['pair/parity/iid8_plugin'][0]
        passed('pure_'+mode+'_plugin_identity')
    pp=np.full((16,3),.1);mm=np.full((16,3),.2)
    ex=core.parity_statistics(pp,mm,np.array([[0,1],[0,2]],dtype=np.int64))
    assert np.all(ex['arrays']['node/parity/even_variance']==0)
    assert ex['summary']['ratio_pair_anti_to_iid']['value'] is None
    assert ex['summary']['ratio_pair_anti_to_iid']['zero_denominator']
    passed('constant_decimal_exact_zero_null_ratio')
    for offset,scale in ((1e12,1.),(0.,1e-12),(1e8,1e-7)):
        pp=p.astype(float)*scale+offset;mm=m.astype(float)*scale+offset
        ex=core.parity_statistics(pp,mm,pairs,3)
        for k,(i,j) in enumerate(pairs):
            _,cov=rational_moments(pp[:,i]-pp[:,j],mm[:,i]-mm[:,j])
            assert abs(ex['arrays']['pair/parity/cov_positive_negative'][k]-cov)<=ex['arrays']['pair/parity/moment_error_budget'][k]
        passed('dynamic_scale_offset_%g_%g'%(offset,scale))
    # A 1/16 versus 1/15 denominator error must not fit the synthetic budget.
    value=a['arrays']['pair/parity/positive_variance']
    wrong=value*(15/16)-value
    raises(lambda:core._assert_identity(wrong,a['arrays']['pair/parity/identity_error_budget'],'wrong_df'),'wrong_denominator_rejected')
    # Simultaneous node permutation, pair canonicalization and unchanged variance.
    perm=np.array([8,2,1,5,7,0,4,3,6]);inv=np.argsort(perm)
    moved=np.sort(inv[pairs],axis=1)
    ex=core.parity_statistics(p[:,perm],m[:,perm],moved,3)['arrays']
    for key in ('positive_variance','negative_variance','even_variance','odd_variance','cov_positive_negative','cov_even_odd'):
        assert np.allclose(ex['pair/parity/'+key],a['arrays']['pair/parity/'+key],rtol=1e-13,atol=0)
    passed('node_order_permutation_variance_equivariance')
    singleton=core.parity_statistics(np.ones((16,1)),np.ones((16,1)),np.empty((0,2),dtype=np.int64))
    assert singleton['summary']['fixed_pair_count']==0 and all(len(v)==0 for k,v in singleton['arrays'].items() if k.startswith('pair/'))
    passed('N1_empty_pair_universe')
    for label,bad in [('nonfinite',np.full((16,3),np.nan)),('wrong_count',np.zeros((15,3))),('wrong_dtype',np.zeros((16,3),dtype=np.int64))]:
        raises(lambda bad=bad:core.parity_statistics(bad,bad,np.array([[0,1]],dtype=np.int64)),label+'_rejected')
    raises(lambda:core.parity_statistics(p,m,np.array([[0,0]],dtype=np.int64)),'self_pair_rejected')
    raises(lambda:core.parity_statistics(p,m,np.array([[0,1],[0,1]],dtype=np.int64)),'duplicate_pair_rejected')
    raises(lambda:core.parity_statistics(p,m,pairs,8193),'oversize_pair_chunk_rejected')
    geo=inputs[-1];raw=inputs[3][core.ARMS[0]][0]
    for rep in range(4):
        theta=inputs[6][core.ARMS[0]][rep];w=inputs[7][core.ARMS[0]][rep]
        out=core.head_stages(raw,geo,theta,w)
        assert np.array_equal(out['stages']['adaptive'],manual_head(raw,geo,theta,w))
        if not out['applicable']['refinement_rank']:
            assert np.array_equal(out['stages']['refinement_rank'],out['stages']['premix'])
        if theta['decision'].endswith('fallback'):
            assert not out['applicable']['oriented'] and not out['applicable']['premix']
        passed('frozen_head_branch_'+str(rep))
    no_ref=dict(decision='keep',flipped=False,reference_type='magnitude',degree_agreement=.4,feature_weight=0.)
    out=core.head_stages(raw,geo,no_ref,.4**2)
    assert not out['applicable']['refinement_rank'] and np.array_equal(out['stages']['refinement_rank'],out['stages']['premix'])
    passed('no_extra_refinement_rank')
    rho=float.fromhex('-0x1.971954d508d56p-2');w=float.fromhex('0x1.43b0c71f87e75p-3')
    theta=dict(no_ref,degree_agreement=rho)
    assert np.array_equal(core.head_stages(raw,geo,theta,w)['stages']['adaptive'],manual_head(raw,geo,theta,w))
    passed('transported_original_runtime_power_used')
    raises(lambda:core.head_stages(raw,geo,theta,.2),'invalid_power_witness_rejected')
    assert core.midrank(np.array([7.]))[0]==.5
    assert np.array_equal(core.midrank(np.array([1.,1.,2.])),np.array([.25,.25,1.]))
    passed('original_midrank_ties_and_N1')
    # Four MC order transitions include zero/nonzero and strict reversal separately.
    vals=np.array([[0.,1.],[1.,1.],[2.,1.],[2.,1.]])
    series=core.pair_series(vals,np.array([[0,1]],dtype=np.int64),1)
    assert np.array_equal(series['sign'].ravel(),[-1,0,1,1])
    assert int(series['tie_transition'].sum())==3 and int(series['strict_flip'].sum())==2
    _,v=rational_moments(vals[:,0]-vals[:,1])
    assert abs(series['variance'][0]-v)<=series['moment_error_budget'][0]
    passed('four_MC_df3_and_six_tie_comparisons')
    # End-to-end schema, mutation and global RNG checks on synthetic only.
    before=copy.deepcopy(inputs);rng_before=np.random.get_state()
    group=core.analyze_group(*inputs,pair_chunk=3)
    assert group['summary']['new_cpu_counterfactual_vectors']==16
    assert len(group['cross_scores'])==32 and len(group['head_validation'])==12
    assert all(check['bitwise'] for check in group['head_validation'])
    for candidate in core.CANDIDATES:
        for rep in range(4):
            for cell,arm in [('00',core.ARMS[0]),('11',candidate)]:
                x=group['cross_scores'][candidate+'/rep'+str(rep)+'/'+cell]
                y=inputs[4][arm][rep]
                assert x.dtype==y.dtype and x.tobytes()==y.tobytes()
    def same(a,b):
        if isinstance(a,np.ndarray):return a.dtype==b.dtype and a.tobytes()==b.tobytes()
        if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    assert same(inputs,before) and same(np.random.get_state(),rng_before)
    passed('full_group_schema_original_corners_no_mutation_no_RNG')
    # Cross-fallback is frozen even for visibly nonconstant replacement raw.
    r0,r1=inputs[3][core.ARMS[0]][0],inputs[3][core.ARMS[1]][0]
    t0=inputs[6][core.ARMS[0]][2];t1=inputs[6][core.ARMS[1]][0]
    f=core.factorial_cells(r0,r1,manual_head(r0,geo,t0,None),manual_head(r1,geo,t1,.4**2),geo,t0,t1,None,.4**2)
    assert np.array_equal(f['scores']['10'],geo['reference'])
    functionals={k:float(np.sum(v*v)) for k,v in f['scores'].items()}
    dec=core.factorial_decomposition(functionals)
    assert abs(dec['total']-(dec['raw_main']+dec['head_main']+dec['interaction']))<1e-14
    assert abs(dec['total']-(dec['symmetric_raw']+dec['symmetric_head']))<1e-14
    passed('whole_theta_exchange_and_nonlinear_functional_decomposition')
    badscore=inputs[4][core.ARMS[0]][0].copy();badscore[0]+=.001
    raises(lambda:core.factorial_cells(r0,r1,badscore,manual_head(r1,geo,t1,.4**2),geo,inputs[6][core.ARMS[0]][0],t1,.4**2,.4**2),'diagonal_replay_failure_rejected')
    # JSON is finite and schema independent of zero/constant values.
    json.dumps(group['summary'],allow_nan=False)
    passed('summary_JSON_finite')
    return dict(status='passed',checks=len(checks),check_names=checks,array_count=len(group['arrays']),
                array_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in group['arrays'].items()},
                cross_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in group['cross_scores'].items()},
                new_real_diagnostics=0,new_model_forwards=0,new_fits=0,labels_read=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=pathlib.Path);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    start=time.time();result=run();here=pathlib.Path(__file__).resolve().parent
    result.update(elapsed_seconds=time.time()-start,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                  source_sha256={name:hashlib.sha256((here/name).read_bytes()).hexdigest() for name in
                    ('pair_head_core.py','check_pair_head_core.py','numerical_policy.json')})
    with args.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','checks','array_count','elapsed_seconds')},allow_nan=False))

if __name__=='__main__':main()
