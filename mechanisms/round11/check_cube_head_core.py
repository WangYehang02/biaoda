"""R11 pure synthetic own QA. No scientific source arrays or labels."""
import argparse,copy,hashlib,json,pathlib,platform,sys,time
from fractions import Fraction as F
import numpy as np
import scipy
import cube_head_core as core


def rank_reference(x):
    values=[float(v) for v in x];n=len(values)
    if n<2:return np.full(n,.5)
    return np.array([float(F(sum(v<a for v in values)*2+sum(v==a for v in values)-1,2*(n-1))) for a in values])


def rounded(a,op,b):
    a,b=F(float(a)),F(float(b))
    return float(a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a/b)


def original_expression(raw,head,w,f,geo):
    """Scalar Fraction-rounded arithmetic; independent rank implementation."""
    r=rank_reference(raw);p=geo['reference']
    if head['decision']=='reference_fallback':return p.astype(float).copy()
    if head['decision']=='raw_fallback':return r.copy()
    angular=head['reference_type']=='angular'
    if head['flipped']:
        o=rank_reference(-raw.astype(float)) if angular else np.array([rounded(1.,'-',x) for x in r])
    else:o=r
    if angular:return np.array([rounded(rounded(.5,'*',a),'+',rounded(.5,'*',b)) for a,b in zip(o,p)])
    degree=geo['degree_rank']
    if head['degree_agreement']<0:degree=np.array([rounded(1.,'-',d) for d in degree])
    den=rounded(1.05,'+',w)
    pre=np.array([rounded(rounded(rounded(a,'+',rounded(.05,'*',b)),'+',rounded(w,'*',d)),'/',den)
                  for a,b,d in zip(o,p,degree)])
    if f==0:return pre
    q=rank_reference(pre);fm=rounded(1.,'-',f)
    return np.array([rounded(rounded(fm,'*',a),'+',rounded(f,'*',e)) for a,e in zip(q,geo['feature_anchor'])])


def fixture(regime='magnitude_refinement',n=7):
    raw0=np.array([0.,2.,2.,3.,4.,5.,6.],dtype=np.float32)[:n]
    raw1=np.array([2.,0.,1.,3.,5.,5.,6.],dtype=np.float64)[:n]
    geo={'reference':np.linspace(.1,.9,n),'degree_rank':np.linspace(.9,.1,n),'feature_anchor':np.linspace(.8,.2,n)}
    h0=dict(decision='keep',flipped=False,reference_type='magnitude',degree_agreement=-.4,feature_weight=.2,agreement=.9,radial_share=.8)
    h1=dict(h0,degree_agreement=-.7,feature_weight=.6,agreement=.85)
    w0,w1=(-.4)**2,(-.7)**2;f0,f1=.2,.6
    if regime=='magnitude_no_refinement':h0['feature_weight']=h1['feature_weight']=f0=f1=0.
    if regime in ('angular','reference_fallback','raw_fallback'):
        for h in (h0,h1):
            h.pop('degree_agreement');h['feature_weight']=0.
            if regime=='angular':h.update(reference_type='angular',decision='flip',flipped=True)
            else:h.update(decision=regime,flipped=False)
        w0=w1=None;f0=f1=0.
    corners={}
    for a,raw in enumerate((raw0,raw1)):
        for b,(h,w,f) in enumerate(((h0,w0,f0),(h1,w1,f1))):corners[str(a)+str(b)]=original_expression(raw,h,w,f,geo)
    return [raw0,raw1,h0,h1,w0,w1,f0,f1,geo,corners]


def run():
    checks=[]
    def passed(x):checks.append(x)
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError,AssertionError,FloatingPointError):passed(name);return
        raise AssertionError('Expected rejection '+name)
    result=None
    for regime in ('magnitude_refinement','magnitude_no_refinement','angular','reference_fallback','raw_fallback'):
        x=fixture(regime);before=copy.deepcopy(x);rng=np.random.get_state();out=core.analyze_cube(*x)
        for cell,score in out['scores'].items():
            a,b,c=map(int,cell);expected=original_expression(x[a],x[2],x[4+b],x[6+c],x[8])
            assert core.exact(score,expected),(regime,cell,score,expected)
        for cell,old in core.CORNER_MAP.items():assert core.exact(out['scores'][cell],x[-1][old])
        assert out['summary']['actual_mixed_arithmetic_evaluations']==(4 if regime=='magnitude_refinement' else 0)
        def same(a,b):
            if isinstance(a,np.ndarray):return core.exact(a,b)
            if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(u,v) for u,v in zip(a,b))
            return a==b
        assert same(x,before) and same(rng,np.random.get_state())
        json.dumps(out['summary'],allow_nan=False)
        if regime=='magnitude_refinement':result=out
        passed(regime+'_all8_Fraction_rounded_parity_and_corners_no_mutation_RNG')
    # Exact ties use minimum-position labels, not sorted-value group IDs.
    old=core.tie_partition(np.array([1.,1.,2.,2.]));new=core.tie_partition(np.array([1.,2.,1.,2.]))
    assert np.array_equal(old['tie_block'],[0,0,2,2]) and np.array_equal(new['tie_block'],[0,1,0,1])
    assert np.array_equal(old['tie_size'],new['tie_size'])
    cmp=core.compare_partitions(old['tie_block'],new['tie_block'])
    assert cmp['split_group_count']==cmp['merge_group_count']==2 and np.all(cmp['membership_changed'])
    assert not cmp['label_changed'][0] and cmp['membership_changed'][0]
    passed('same_size_replaced_members_split_and_merge')
    a=core.tie_partition(np.array([1.,2.,3.]));b=core.tie_partition(np.array([3.,2.,1.]))
    cmp=core.compare_partitions(a['tie_block'],b['tie_block'])
    assert cmp['partition_equal'] and not np.any(cmp['membership_changed'])
    assert not np.array_equal(core.midrank(np.array([1.,2.,3.])),core.midrank(np.array([3.,2.,1.])))
    passed('strict_order_swap_not_false_tie_membership_change')
    tied=core.tie_partition(np.array([0.,-0.,0.,-0.]))
    assert np.array_equal(tied['tie_block'],[0,0,0,0]) and np.array_equal(tied['tie_size'],[4,4,4,4])
    passed('signed_zeros_are_original_exact_ties')
    assert np.array_equal(core.tie_partition(np.array([9.]))['tie_size'],[1]) and core.midrank(np.array([9.]))[0]==.5
    passed('singleton_rank_and_tie')
    # A whole cube for N=1 retains inactive source branch semantics.
    out=core.analyze_cube(*fixture('reference_fallback',1));assert len(out['scores'])==8
    passed('singleton_fallback_cube')
    # Both weights are distinct, but whole rank stays fixed and feature equals q.
    x=fixture(n=3);x[0]=np.array([0.,1.,2.]);x[1]=np.array([1.,2.,3.])
    x[8]={'reference':np.array([.1,.5,.9]),'degree_rank':np.array([.1,.5,.9]),'feature_anchor':np.array([0.,.5,1.])}
    for h,rho in zip(x[2:4],(.2,.3)):h['degree_agreement']=rho
    x[4],x[5]=.2**2,.3**2
    x[-1]={str(a)+str(b):original_expression(x[a],x[2+b],x[4+b],x[6+b],x[8]) for a in (0,1) for b in (0,1)}
    out=core.analyze_cube(*x)
    assert out['summary']['actual_mixed_arithmetic_evaluations']==4
    assert all(v['complete_rank_equal'] for v in out['summary']['endpoint_comparisons'].values())
    assert all(v['canonical_bitwise'] for v in out['summary']['invariance'].values())
    assert core.exact(out['scores']['000'],out['scores']['001'])
    passed('rank_equal_or_output_equal_does_not_alias_different_parameters')
    # No-refinement keeps continuous premix values, while weak order stays fixed.
    for h in x[2:4]:h['feature_weight']=0.
    x[6]=x[7]=0.
    x[-1]={str(a)+str(b):original_expression(x[a],x[2+b],x[4+b],x[6+b],x[8]) for a in (0,1) for b in (0,1)}
    out=core.analyze_cube(*x)
    assert all(v['canonical_weak_order_equal'] for v in out['summary']['invariance'].values())
    assert any(not v['canonical_bitwise'] for v in out['summary']['invariance'].values())
    assert out['summary']['actual_mixed_arithmetic_evaluations']==0
    passed('f_zero_score_changes_but_weak_order_invariant')
    # An exact endpoint tie split under the two given weights; no new weight probes.
    x=fixture(n=5);x[0]=np.arange(5,dtype=float);x[1]=np.arange(5,dtype=float)+1
    x[8]={'reference':np.array([0.,0.,.2,.4,.8]),'degree_rank':np.array([1.,0.,0.,0.,0.]),'feature_anchor':np.linspace(0,1,5)}
    x[2]['degree_agreement']=.5;x[3]['degree_agreement']=.8;x[4]=.5**2;x[5]=.8**2
    x[-1]={str(a)+str(b):original_expression(x[a],x[2+b],x[4+b],x[6+b],x[8]) for a in (0,1) for b in (0,1)}
    out=core.analyze_cube(*x)
    assert out['arrays']['raw0/w0/tie_block'][0]==out['arrays']['raw0/w0/tie_block'][1]
    assert out['summary']['endpoint_comparisons']['raw0']['split_group_count']>=1
    assert np.any(out['arrays']['raw0/comparison/rank_changed'])
    passed('original_endpoint_tie_split_and_rank_crossing')
    # Same-signature old corners can carry a separately retained source ULP.
    x=fixture();x[3]=copy.deepcopy(x[2]);x[5]=x[4];x[7]=x[6]
    x[-1]={str(a)+str(b):original_expression(x[a],x[2+b],x[4+b],x[6+b],x[8]) for a in (0,1) for b in (0,1)}
    x[-1]['01']=np.nextafter(x[-1]['01'],np.inf)
    out=core.analyze_cube(*x)
    assert core.exact(out['scores']['011'],x[-1]['01'])
    assert out['aliases']['001']['source_cell']=='000' and core.exact(out['scores']['001'],x[-1]['00'])
    assert any(not v['bitwise'] for v in out['summary']['same_signature_original_corner_differences'])
    assert any(not v['stored_bitwise'] and v['canonical_bitwise'] for v in out['summary']['invariance'].values())
    passed('same_signature_native_bytes_retained_lex_alias_canonical_invariance')
    # Transported original-runtime square differs by one ULP from this host mul.
    x=fixture();rho=float.fromhex('-0x1.971954d508d56p-2');w=float.fromhex('0x1.43b0c71f87e75p-3')
    x[2]['degree_agreement']=rho;x[4]=w
    x[-1]={str(a)+str(b):original_expression(x[a],x[2+b],x[4+b],x[6+b],x[8]) for a in (0,1) for b in (0,1)}
    out=core.analyze_cube(*x)
    assert out['summary']['w_hex'][0]==w.hex()
    passed('source_runtime_power_binary_witness')
    x=fixture();x[3]['degree_agreement']=.7
    reject('degree_sign_mismatch_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[3]['feature_weight']=x[7]=0.
    reject('refinement_active_mismatch_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[6]=.20000000000000004
    reject('feature_binary_identity_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[4]=.25
    reject('power_identity_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[0][0]=np.nan
    reject('nonfinite_raw_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[-1]['00'][0]+=.001
    reject('changed_original_corner_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[3]['radial_share']=.7
    reject('fixed_graph_metadata_mismatch_rejected',lambda:core.analyze_cube(*x))
    x=fixture();x[-1].pop('00')
    reject('missing_corner_rejected',lambda:core.analyze_cube(*x))
    # Exact algebra using nonzero baseline, two-way and three-way components.
    co={'R':F(2),'W':F(-3),'F':F(4),'RW':F(5),'RF':F(-2),'WF':F(7),'RWF':F(12)}
    values={}
    for cell in core.CELLS:
        r,w,f=map(int,cell);values[cell]=float(F(10)+co['R']*r+co['W']*w+co['F']*f+co['RW']*r*w+co['RF']*r*f+co['WF']*w*f+co['RWF']*r*w*f)
    dec=core.factorial_decomposition(values)
    assert all(float(dec['moebius'][k])==float(v) for k,v in co.items())
    assert float(sum(dec['shapley'].values()))==values['111']-values['000']
    assert float(dec['shapley']['W']+dec['shapley']['F']-dec['R10_grouped_head'])==2.
    assert float(dec['shapley']['R']-dec['R10_grouped_raw'])==-2.
    assert float(dec['grouped_W']+dec['grouped_F'])==float(dec['R10_grouped_head'])
    passed('Fraction_Moebius_Shapply_grouped_bridge_third_order_correction')
    zero={k:0. for k in core.CELLS};zero['100']=3.;zero['010']=-2.
    dec=core.factorial_decomposition(zero);assert dec['total']==0 and np.isfinite(dec['grouped_W'])
    passed('zero_total_without_contribution_division')
    invalid=dict(values);invalid['111']=float('nan')
    reject('nonfinite_functional_rejected',lambda:core.factorial_decomposition(invalid))
    assert result is not None and len(result['arrays'])==44
    return dict(status='passed',checks=len(checks),check_names=checks,array_schema={k:dict(dtype=str(v.dtype),shape=list(v.shape)) for k,v in result['arrays'].items()},
                score_schema={k:dict(dtype=str(v.dtype),shape=list(v.shape)) for k,v in result['scores'].items()},
                expected_top_level_keys=sorted(result),new_real_scores=0,new_model_forwards=0,new_fits=0,labels_read=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=pathlib.Path,required=True);args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    started=time.time();result=run();p=pathlib.Path(__file__).resolve().parent
    result.update(elapsed_seconds=time.time()-started,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        source_sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('cube_head_core.py','check_cube_head_core.py','numerical_policy.json')})
    with args.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','checks','elapsed_seconds')}))
if __name__=='__main__':main()
