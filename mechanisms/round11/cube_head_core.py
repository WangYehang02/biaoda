"""R11 pure CPU frozen-head cube. No files, labels, models, RNG or fitting.

Only the two original w/f endpoints are used. Original R10 corners retain
their bytes; aliases are determined by effective binary operator signatures,
never by output closeness, observed ranks or detection performance.
"""
import numpy as np
from scipy.stats import rankdata

CELLS = tuple(format(i, '03b') for i in range(8))
CORNER_MAP = {'000':'00','011':'01','100':'10','111':'11'}
MIXED_CELLS = ('001','010','101','110')
SCORE_RTOL = 2e-12
SCORE_ATOL = 2e-12
VARIABLE_HEAD_FIELDS = {'agreement','flipped','decision','model_weight','feature_weight','degree_agreement'}


def effective_policy():
    return dict(schema_version=1,dtype='float64',score_replay_rtol=SCORE_RTOL,score_replay_atol=SCORE_ATOL,
        tie_rule='exact represented equality; no epsilon',tie_block='minimum zero-based node position',
        alias_rule='effective binary signature only; lexicographic original corners before computed mixed cells',
        corner_rule='strict replay then preserve original dtype and bytes',
        square_rule='transported original scalar within one adjacent double of float(rho)*float(rho)',
        inactive_placeholders=dict(premix=0.,premix_rank=.5,tie_size='N',tie_block=0),
        invariant='canonical expression replay bitwise equality when eligible; stored discrepancy reported separately',
        mixed_cells=list(MIXED_CELLS),corner_map=dict(CORNER_MAP),new_nn=0,new_fits=0)


def _vector(value,name,n=None):
    if not isinstance(value,np.ndarray) or value.dtype not in (np.dtype('float32'),np.dtype('float64')):
        raise TypeError(name+' must be a float32/float64 array')
    if value.ndim!=1 or len(value)<1 or (n is not None and len(value)!=n) or not np.isfinite(value).all():
        raise ValueError(name+' must be a finite, nonempty, shape-matched vector')
    return value


def exact(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()


def midrank(value):
    value=np.asarray(value,dtype=np.float64)
    if value.ndim!=1 or not np.isfinite(value).all():raise ValueError('Finite rank vector required')
    if len(value)<2:return np.full(value.shape,.5,dtype=np.float64)
    return (rankdata(value,method='average')-1)/(len(value)-1)


def tie_partition(value):
    """Exact tie membership, canonical labels independent of value ordering."""
    value=np.asarray(value,dtype=np.float64)
    if value.ndim!=1 or not len(value) or not np.isfinite(value).all():raise ValueError('Finite nonempty tie vector required')
    n=len(value);order=np.argsort(value,kind='mergesort');ordered=value[order]
    starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
    sizes=np.diff(np.r_[starts,n]).astype(np.int64)
    minimum=np.minimum.reduceat(order,starts).astype(np.int64)
    block=np.empty(n,dtype=np.int64);size=np.empty(n,dtype=np.int64)
    block[order]=np.repeat(minimum,sizes);size[order]=np.repeat(sizes,sizes)
    return dict(tie_block=block,tie_size=size,block_count=len(starts),nontrivial_block_count=int(np.count_nonzero(sizes>1)),
                tied_node_count=int(np.sum(sizes[sizes>1])))


def compare_partitions(old,new):
    old=np.asarray(old);new=np.asarray(new)
    if old.dtype!=np.int64 or new.dtype!=np.int64 or old.shape!=new.shape or old.ndim!=1 or not len(old):
        raise ValueError('Same-shape int64 canonical tie blocks required')
    n=len(old)
    if np.any(old<0) or np.any(new<0) or np.any(old>=n) or np.any(new>=n):raise ValueError('Tie block range')
    def split(a,b):
        lo=np.full(n,n,dtype=np.int64);hi=np.full(n,-1,dtype=np.int64)
        np.minimum.at(lo,a,b);np.maximum.at(hi,a,b)
        affected=lo[a]!=hi[a]
        return affected,int(len(np.unique(a[affected])))
    split_nodes,split_groups=split(old,new);merge_nodes,merge_groups=split(new,old)
    return dict(label_changed=old!=new,split_member=split_nodes,merge_member=merge_nodes,
                membership_changed=split_nodes|merge_nodes,partition_equal=bool(np.array_equal(old,new)),
                split_group_count=split_groups,merge_group_count=merge_groups,
                split_node_count=int(np.count_nonzero(split_nodes)),merge_node_count=int(np.count_nonzero(merge_nodes)))


def _state(head):
    decision=head['decision'];fallback=decision in ('reference_fallback','raw_fallback')
    if decision not in ('reference_fallback','raw_fallback','keep','flip'):raise ValueError('Unknown head decision')
    if bool(head['flipped'])!=(decision=='flip'):raise ValueError('Inconsistent frozen polarity')
    if head['reference_type'] not in ('angular','magnitude'):raise ValueError('Unknown geometry type')
    rho=head.get('degree_agreement')
    return dict(decision=decision,flipped=bool(head['flipped']),reference_type=head['reference_type'],
        fallback=fallback,degree_negative=None if rho is None else bool(float(rho)<0),
        refinement_active=bool(float(head.get('feature_weight',0.))>0),
        graph_diagnostics={k:v for k,v in head.items() if k not in VARIABLE_HEAD_FIELDS})


def _validate_weight(head,w):
    used=head['reference_type']=='magnitude' and head['decision'] not in ('raw_fallback','reference_fallback')
    if not used:
        if w is not None:raise ValueError('Unused degree scalar must remain null')
        return None
    rho=float(head['degree_agreement'])
    if w is None or not np.isfinite(w) or not np.isfinite(rho) or abs(rho)>1 or not 0<=w<=1:
        raise ValueError('Invalid authenticated degree scalar')
    center=rho*rho
    if not np.nextafter(center,-np.inf)<=w<=np.nextafter(center,np.inf):raise ValueError('Original-runtime square guard')
    return float(w)


def _signature(raw_level,head,w,f):
    decision=head['decision']
    if decision=='reference_fallback':return ('reference_fallback',)
    if decision=='raw_fallback':return ('raw_fallback',raw_level)
    if head['reference_type']=='angular':return ('angular',raw_level,bool(head['flipped']))
    return ('magnitude',raw_level,bool(head['flipped']),bool(float(head['degree_agreement'])<0),
            float(w).hex(),'refinement' if f>0 else 'no_refinement',float(f).hex() if f>0 else 'unused_zero_f')


def _raw_state(raw,head,geometry):
    rank=midrank(raw)
    decision=head['decision']
    if decision=='reference_fallback':return dict(rank=rank,inactive_score=geometry['reference'].copy())
    if decision=='raw_fallback':return dict(rank=rank,inactive_score=rank.copy())
    angular=head['reference_type']=='angular'
    oriented=(midrank(-np.asarray(raw,dtype=np.float64)) if angular else 1-rank) if head['flipped'] else rank.copy()
    if angular:return dict(rank=rank,oriented=oriented,inactive_score=.5*oriented+.5*geometry['reference'])
    return dict(rank=rank,oriented=oriented)


def _premix(raw_state,head,w,geometry):
    degree=1-geometry['degree_rank'] if float(head['degree_agreement'])<0 else geometry['degree_rank']
    # Keep the original positive common denominator and expression order.
    return (raw_state['oriented']+.05*geometry['reference']+w*degree)/(1.05+w)


def _score(raw_state,premix,rank,f,geometry):
    if 'inactive_score' in raw_state:return raw_state['inactive_score'].copy()
    if f>0:return (1-f)*rank+f*geometry['feature_anchor']
    return premix.copy()


def _replay_check(replayed,saved):
    _vector(saved,'R10 corner',len(replayed))
    if not np.allclose(replayed,saved,rtol=SCORE_RTOL,atol=SCORE_ATOL):
        raise ValueError('Original R10 corner fails unchanged score replay criterion')
    return dict(max_abs=float(np.max(abs(replayed-saved))),bitwise=exact(replayed,saved),rtol=SCORE_RTOL,atol=SCORE_ATOL)


def analyze_cube(raw0,raw1,head0,head1,w0,w1,f0,f1,geometry,r10_corners):
    """Return scores/arrays/summary/aliases/corner_validation for ONE cube.

    Complete metadata and both donor f scalars are verified before any score
    computation. Original four corners are replayed first. Mixed aliases use
    effective signatures and fixed lexicographic original-cell priority.
    Full-node arrays retain minimum-position tie identities and actual splits
    and merges. No pair sampling, interpolation or root search is performed.
    """
    _vector(raw0,'raw0');n=len(raw0);_vector(raw1,'raw1',n)
    if set(geometry)!={'reference','degree_rank','feature_anchor'}:raise ValueError('Exact geometry keys required')
    geo={k:_vector(v,k,n).astype(np.float64,copy=False) for k,v in geometry.items()}
    if set(r10_corners)!={'00','10','01','11'}:raise ValueError('All four authoritative R10 corners required')
    state0,state1=_state(head0),_state(head1)
    if state0!=state1:raise ValueError('Discrete/fixed graph state mismatch; no row filtering permitted')
    weights=(_validate_weight(head0,w0),_validate_weight(head1,w1))
    fs=(float(f0),float(f1))
    for head,f in zip((head0,head1),fs):
        if not np.isfinite(f) or not 0<=f<=1 or f.hex()!=float(head.get('feature_weight',0.)).hex():
            raise ValueError('Feature scalar must equal its original logged binary value')
    fallback=state0['fallback'];angular=head0['reference_type']=='angular' and not fallback
    applicable=not fallback and not angular
    regime='fallback' if fallback else 'angular' if angular else 'magnitude_refinement' if fs[0]>0 else 'magnitude_no_refinement'
    if angular and (fs[0]!=0 or fs[1]!=0):raise ValueError('Angular branch has no feature refinement')
    raw_states=[_raw_state(raw,head0,geo) for raw in (raw0,raw1)]
    endpoints={};arrays={};endpoint_meta={}
    for a in (0,1):
        for b in (0,1):
            prefix=f'raw{a}/w{b}/'
            if applicable:
                premix=_premix(raw_states[a],head0,weights[b],geo)
                q=midrank(premix);ties=tie_partition(premix)
            else:
                premix=np.zeros(n,dtype=np.float64);q=np.full(n,.5,dtype=np.float64)
                ties=dict(tie_size=np.full(n,n,dtype=np.int64),tie_block=np.zeros(n,dtype=np.int64),
                          block_count=1,nontrivial_block_count=int(n>1),tied_node_count=n if n>1 else 0)
            endpoints[(a,b)]=dict(premix=premix,premix_rank=q,**ties)
            for key in ('premix','premix_rank','tie_size','tie_block'):arrays[prefix+key]=endpoints[(a,b)][key]
            endpoint_meta[f'raw{a}/w{b}']=dict(applicable=applicable,refinement_executed=applicable and fs[0]>0,
                rank_diagnostic_only=applicable and fs[0]==0,
                inactive_placeholder=not applicable,block_count=ties['block_count'],
                nontrivial_block_count=ties['nontrivial_block_count'],tied_node_count=ties['tied_node_count'])
    canonical={};scores={};aliases={};corner_validation={};signature_sources={};duplicate_corner_records=[]
    def compute(cell):
        a,b,c=map(int,cell);e=endpoints[(a,b)]
        return _score(raw_states[a],e['premix'],e['premix_rank'],fs[c],geo)
    def signature(cell):
        a,b,c=map(int,cell);return _signature(a,head0,weights[b],fs[c])
    # All original corners enter the alias registry BEFORE any new mixed cell.
    for cell in sorted(CORNER_MAP):
        old=r10_corners[CORNER_MAP[cell]];canonical[cell]=compute(cell)
        corner_validation[cell]=dict(r10_cell=CORNER_MAP[cell],**_replay_check(canonical[cell],old))
        scores[cell]=old.copy(order='C');sig=signature(cell)
        aliases[cell]=dict(kind='reused_R10_corner',effective_signature=list(sig),source_cell=None,
                           source_R10_cell=CORNER_MAP[cell],actual_new_arithmetic=False)
        if sig in signature_sources:
            other=signature_sources[sig]
            duplicate_corner_records.append(dict(first=other,second=cell,bitwise=exact(scores[other],scores[cell]),
                max_abs=float(np.max(abs(scores[other].astype(float)-scores[cell].astype(float))))))
        else:signature_sources[sig]=cell
    computed=0
    for cell in MIXED_CELLS:
        sig=signature(cell)
        if sig in signature_sources:
            source=signature_sources[sig]
            scores[cell]=scores[source].copy(order='C');canonical[cell]=canonical[source].copy()
            aliases[cell]=dict(kind='exact_operator_alias',effective_signature=list(sig),source_cell=source,
                source_R10_cell=CORNER_MAP.get(source),actual_new_arithmetic=False,
                reason='same raw level and same effective binary operator, or original reference-only fallback')
        else:
            canonical[cell]=compute(cell);scores[cell]=canonical[cell].copy();signature_sources[sig]=cell;computed+=1
            aliases[cell]=dict(kind='new_mixed_arithmetic',effective_signature=list(sig),source_cell=None,
                               source_R10_cell=None,actual_new_arithmetic=True)
    comparisons={};invariance={}
    for a in (0,1):
        e0,e1=endpoints[(a,0)],endpoints[(a,1)];prefix=f'raw{a}/comparison/'
        partition=compare_partitions(e0['tie_block'],e1['tie_block'])
        rank_changed=e0['premix_rank']!=e1['premix_rank']
        arrays[prefix+'rank_changed']=rank_changed
        arrays[prefix+'rank_difference']=e1['premix_rank']-e0['premix_rank']
        for key in ('label_changed','split_member','merge_member','membership_changed'):arrays[prefix+'tie_'+key]=partition[key]
        q_equal=exact(e0['premix_rank'],e1['premix_rank'])
        comparisons[f'raw{a}']=dict(applicable=applicable,complete_rank_equal=q_equal,
            changed_rank_nodes=int(np.count_nonzero(rank_changed)),tie_partition_equal=partition['partition_equal'],
            split_group_count=partition['split_group_count'],merge_group_count=partition['merge_group_count'],
            split_node_count=partition['split_node_count'],merge_node_count=partition['merge_node_count'],
            membership_changed_nodes=int(np.count_nonzero(partition['membership_changed'])))
        for c in (0,1):
            lo,hi=f'{a}0{c}',f'{a}1{c}';x,y=canonical[lo],canonical[hi];sx,sy=scores[lo],scores[hi]
            native_equal=exact(x,y);stored_equal=exact(sx,sy)
            is_refined=applicable and fs[c]>0
            eligible=applicable and q_equal
            if eligible and is_refined and not native_equal:raise AssertionError('Canonical refined rank-cell invariance failed')
            canonical_weak_order_equal=bool(np.array_equal(midrank(x),midrank(y)))
            stored_weak_order_equal=bool(np.array_equal(midrank(sx),midrank(sy)))
            if eligible and not is_refined and not canonical_weak_order_equal:raise AssertionError('Canonical no-refinement weak-order invariance failed')
            key=f'raw{a}/f{c}';ip='invariance/'+key+'/'
            arrays[ip+'canonical_unequal']=x!=y;arrays[ip+'stored_unequal']=sx!=sy
            arrays[ip+'canonical_abs_difference']=abs(x-y)
            arrays[ip+'stored_abs_difference']=abs(sx.astype(float)-sy.astype(float))
            invariance[key]=dict(applicable=applicable,eligible=eligible,refinement_executed=is_refined,
                tested_invariant='equal_scores' if is_refined else 'equal_weak_order' if applicable else 'inactive_branch',
                canonical_bitwise=native_equal,stored_bitwise=stored_equal,
                canonical_weak_order_equal=canonical_weak_order_equal,stored_weak_order_equal=stored_weak_order_equal,
                canonical_max_abs=float(np.max(abs(x-y))),stored_max_abs=float(np.max(abs(sx.astype(float)-sy.astype(float)))),
                theoretical_predicate_uses_canonical_complete_rank_vectors=True)
    if any(not np.isfinite(x).all() for x in list(scores.values())+list(arrays.values())):raise FloatingPointError('Nonfinite cube output')
    if regime!='magnitude_refinement' and computed!=0:raise AssertionError('Inactive/no-refinement branch created unnecessary mixed arithmetic')
    if computed>4:raise AssertionError('Exceeded fixed mixed-cell budget')
    summary=dict(schema_version=1,node_count=n,regime=regime,discrete_state_equal=True,
        discrete_state=state0,raw_levels=2,w_hex=[None if w is None else w.hex() for w in weights],f_hex=[f.hex() for f in fs],
        logical_cells=8,reused_R10_corners=4,logical_mixed_cells=4,actual_mixed_arithmetic_evaluations=computed,
        mixed_aliases=4-computed,corner_replays=4,premix_endpoint_evaluations=4 if applicable else 0,
        premix_rank_diagnostic_evaluations=4 if applicable else 0,canonical_invariance_rank_comparisons=4,
        stored_invariance_rank_comparisons=4,endpoint_metadata=endpoint_meta,
        endpoint_comparisons=comparisons,invariance=invariance,same_signature_original_corner_differences=duplicate_corner_records,
        alias_priority='all original corners in lexicographic order, then mixed cells in lexicographic order',
        inactive_placeholder='premix zero, rank .5, tie_size N, tie_block zero; applicable false',
        new_model_forwards=0,new_fits=0,new_detection_candidates=0,labels_read=False,
        no_intermediate_coefficients=True,no_root_search=True)
    return dict(scores={key:scores[key] for key in CELLS},arrays=arrays,summary=summary,
                aliases={key:aliases[key] for key in CELLS},corner_validation=corner_validation)


def factorial_decomposition(values):
    """Eight precomputed scalar functionals; no labels or metric computation."""
    if set(values)!=set(CELLS):raise ValueError('Eight functional cells required')
    u={key:np.asarray(value,dtype=np.float64) for key,value in values.items()}
    if len({v.shape for v in u.values()})!=1 or any(not np.isfinite(v).all() for v in u.values()):raise ValueError('Finite shape-matched functionals required')
    m={};factors={'R':0,'W':1,'F':2}
    for bits in CELLS[1:]:
        names=''.join(k for k,p in factors.items() if bits[p]=='1')
        indices=[p for p in range(3) if bits[p]=='1'];total=np.zeros_like(u['000'])
        for mask in range(1<<len(indices)):
            cell=['0','0','0'];count=0
            for j,p in enumerate(indices):
                if mask&(1<<j):cell[p]='1';count+=1
            total=total+((-1)**(len(indices)-count))*u[''.join(cell)]
        m[names]=total
    phi={k:m[k]+sum((m[p]/2 for p in ('RW','RF','WF') if k in p),np.zeros_like(u['000']))+m['RWF']/3 for k in factors}
    conditional={}
    for a in ('0','1'):
        conditional[a]=dict(W=((u[a+'10']-u[a+'00'])+(u[a+'11']-u[a+'01']))/2,
                            F=((u[a+'01']-u[a+'00'])+(u[a+'11']-u[a+'10']))/2)
    grouped_W=(conditional['0']['W']+conditional['1']['W'])/2
    grouped_F=(conditional['0']['F']+conditional['1']['F'])/2
    head=((u['011']-u['000'])+(u['111']-u['100']))/2
    raw=((u['100']-u['000'])+(u['111']-u['011']))/2
    return dict(total=u['111']-u['000'],moebius=m,shapley=phi,conditional_head=conditional,
                grouped_W=grouped_W,grouped_F=grouped_F,R10_grouped_head=head,R10_grouped_raw=raw,
                grouping_correction=m['RWF']/6)
