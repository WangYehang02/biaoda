"""R10 frozen-output, label-free CPU covariance and head-exchange core.

No file I/O, RNG, models, fitting, labels, or adaptive coefficient estimation.
All node-pair work is chunked.  The independent unit remains a whole graph's
source matrix; the M pairs are never treated as independent datasets.
"""
import numpy as np
from scipy.stats import rankdata

ARMS = ("paired_single_reference", "iid8_raw_mean", "antithetic8_raw_mean")
CANDIDATES = ARMS[1:]
STAGES = ("raw", "raw_rank", "oriented", "premix", "refinement_rank", "adaptive", "fixed")
REPLICATE_COMPARISONS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
MAX_PAIR_CHUNK = 8192
EPS = np.finfo(np.float64).eps
TINY = np.finfo(np.float64).tiny
MOMENT_FACTOR = 512.0
IDENTITY_FACTOR = 8.0
SCORE_RTOL = 2e-12
SCORE_ATOL = 2e-12
PARITY_FIELDS = (
    "positive_mean", "negative_mean", "even_mean", "odd_mean",
    "positive_variance", "negative_variance", "even_variance", "odd_variance",
    "cov_positive_negative", "cov_even_odd", "iid8_plugin", "anti8_plugin",
    "plugin_difference", "max_abs_observation", "observation_spread",
    "mean_error_budget", "moment_error_budget", "identity_error_budget",
    "identity_covariance_residual", "identity_pooled_residual",
    "identity_positive_residual", "identity_negative_residual",
    "identity_plugin_residual", "covariance_numerical_floor")
CROSS_FIELDS = (
    "node_i_cov_positive_negative", "node_j_cov_positive_negative",
    "cov_positive_i_negative_j", "cov_positive_j_negative_i",
    "node_i_even_variance", "node_j_even_variance", "cov_even_i_even_j",
    "node_i_odd_variance", "node_j_odd_variance", "cov_odd_i_odd_j",
    "cross_covariance_residual", "even_cancellation_residual", "odd_cancellation_residual",
    "both_nodes_negative_pair_positive", "sign_mismatch_numerical_floor")


def effective_policy():
    """Machine-readable actual constants; runner compares to the locked file."""
    return dict(schema_version=1,dtype="float64",max_pair_chunk=MAX_PAIR_CHUNK,
                centering="translated_first_observation_sequential_sum",
                parity_observations=16,parity_denominator=15,
                mc_observations=4,mc_denominator=3,
                machine_epsilon=float(EPS),minimum_normal=float(TINY),
                moment_factor=MOMENT_FACTOR,identity_factor=IDENTITY_FACTOR,mean_factor=64.0,
                moment_budget="512*eps*(spread**2 + amplitude*spread + eps*amplitude**2) + 512*tiny",
                identity_budget="8*moment_budget",mean_budget="64*eps*amplitude + 64*tiny",
                floor_rule="abs(covariance)<=moment_budget; variance<=moment_budget; no deletion",
                source_amplitude="maximum absolute original selected P/M or four-MC node values",
                source_spread="node:max(ptp(P),ptp(M)); pair:2*max ptp of selected original node observations",
                score_replay_rtol=SCORE_RTOL,score_replay_atol=SCORE_ATOL,
                weight_guard="original runtime witness within one adjacent double of float(rho)*float(rho)",
                statistical_or_interval_certificate=False)


def _float_array(x, name, shape=None):
    if not isinstance(x, np.ndarray) or x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError(name + " must be a float32/float64 NumPy array")
    if shape is not None and x.shape != shape:
        raise ValueError(name + " has an invalid shape")
    if not np.isfinite(x).all():
        raise ValueError(name + " contains nonfinite values")
    return x


def _pairs(pairs, n, pair_chunk):
    if type(pair_chunk) is not int or not 1 <= pair_chunk <= MAX_PAIR_CHUNK:
        raise ValueError("pair_chunk must be an integer in [1,8192]")
    if not isinstance(pairs, np.ndarray) or pairs.dtype != np.dtype("int64") or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise TypeError("pairs must have dtype int64 and shape [M,2]")
    if np.any(pairs < 0) or np.any(pairs >= n) or np.any(pairs[:, 0] >= pairs[:, 1]):
        raise ValueError("pairs must satisfy 0 <= i < j < N")
    if len(pairs) and len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("pairs must be unique")
    return pairs


def _blocks(count, size):
    for start in range(0, count, size):
        yield slice(start, min(count, start + size))


def _center(x):
    """Stable sample centering via a first-observation translation.

    Centered values use (x-x0)-mean(x-x0), mathematically x-mean(x).
    This avoids subtracting a rounded, very large reported mean. Exact
    constant columns remain exactly zero without any tolerance or epsilon.
    The reported mean itself is the float64 value x0+mean(x-x0).
    Sequential observation-axis sums make results independent of pair chunks.
    """
    x = np.asarray(x, dtype=np.float64)
    shifted = x - x[0]
    offset = np.zeros(x.shape[1:], dtype=np.float64)
    for row in shifted:
        offset += row
    offset /= len(x)
    centered = shifted - offset
    return x[0] + offset, centered


def _second(a, b):
    total = np.zeros(a.shape[1:], dtype=np.float64)
    for x, y in zip(a, b):
        total += x * y
    return total / (len(a) - 1)


def _covariance(a, b):
    return _second(_center(a)[1], _center(b)[1])


def _budgets(max_abs, spread):
    # A technical floating-point identity gate, NOT an interval certificate
    # or statistical uncertainty bound. The eps*A*spread term permits the
    # rounding incurred when forming even/odd values and node differences.
    with np.errstate(over="raise", invalid="raise"):
        base = spread * spread + max_abs * spread + EPS * max_abs * max_abs
        moment = MOMENT_FACTOR * EPS * base + MOMENT_FACTOR * TINY
        mean = 64.0 * EPS * max_abs + 64.0 * TINY
    return mean, moment, IDENTITY_FACTOR * moment


def _assert_identity(residual, budget, name):
    if not np.isfinite(residual).all() or not np.isfinite(budget).all() or np.any(np.abs(residual) > budget):
        raise FloatingPointError("Numerical identity failed: " + name)


def _parity(p, m, a=None, b=None, source_abs=None, source_spread=None):
    p, m = np.asarray(p, dtype=np.float64), np.asarray(m, dtype=np.float64)
    a = (p + m) / 2.0 if a is None else a
    b = (p - m) / 2.0 if b is None else b
    rows = (p, m, a, b)
    centers = [_center(x) for x in rows]
    means = [x[0] for x in centers]
    variances = [_second(x[1], x[1]) for x in centers]
    vp, vm, va, vb = variances
    cpm = _second(centers[0][1], centers[1][1])
    cab = _second(centers[2][1], centers[3][1])
    amplitude = np.maximum(np.max(np.abs(p), axis=0), np.max(np.abs(m), axis=0)) if source_abs is None else source_abs
    spread = np.maximum(np.ptp(p, axis=0), np.ptp(m, axis=0)) if source_spread is None else source_spread
    mean_budget, moment_budget, identity_budget = _budgets(amplitude, spread)
    iid, anti = (vp + vm) / 16.0, va / 4.0
    out = dict(zip(("positive_mean", "negative_mean", "even_mean", "odd_mean"), means))
    out.update(zip(("positive_variance", "negative_variance", "even_variance", "odd_variance"), variances))
    out.update(cov_positive_negative=cpm, cov_even_odd=cab, iid8_plugin=iid, anti8_plugin=anti,
               plugin_difference=anti-iid, max_abs_observation=amplitude, observation_spread=spread,
               mean_error_budget=mean_budget, moment_error_budget=moment_budget, identity_error_budget=identity_budget,
               identity_covariance_residual=(va-vb)-cpm,
               identity_pooled_residual=(vp+vm)/2.0-(va+vb),
               identity_positive_residual=vp-(va+vb+2.0*cab),
               identity_negative_residual=vm-(va+vb-2.0*cab),
               identity_plugin_residual=(anti-iid)-cpm/8.0,
               covariance_numerical_floor=np.abs(cpm) <= moment_budget)
    for key in PARITY_FIELDS:
        if key.startswith("identity_") and key.endswith("_residual"):
            _assert_identity(out[key], identity_budget, key)
    return out


def _summary(x):
    x = np.asarray(x)
    if not x.size:
        return dict(count=0, mean=None, minimum=None, maximum=None, zero_count=0)
    return dict(count=int(x.size), mean=float(np.mean(x, dtype=np.float64)), minimum=float(np.min(x)),
                maximum=float(np.max(x)), zero_count=int(np.count_nonzero(x == 0)))


def _ratio(numerator, denominator):
    if numerator is None or denominator is None:
        return dict(value=None, numerator=numerator, denominator=denominator, zero_denominator=False, empty=True)
    n, d = float(numerator), float(denominator)
    if not np.isfinite(n) or not np.isfinite(d):
        raise ValueError("Nonfinite ratio inputs")
    if d == 0.0:
        return dict(value=None, numerator=n, denominator=d, zero_denominator=True, empty=False)
    value = n / d
    if not np.isfinite(value):
        raise FloatingPointError("Diagnostic ratio overflow")
    return dict(value=value, numerator=n, denominator=d, zero_denominator=False, empty=False)


def parity_statistics(positive, negative, pairs, pair_chunk=8192):
    """Sixteen whole-source pairs -> node and fixed-node-pair centered stats."""
    _float_array(positive, "positive")
    if positive.ndim != 2 or positive.shape[0] != 16 or positive.shape[1] < 1:
        raise ValueError("positive must have shape [16,N], N>=1")
    _float_array(negative, "negative", positive.shape)
    n = positive.shape[1]
    _pairs(pairs, n, pair_chunk)
    arrays = {}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for sl in _blocks(n, pair_chunk):
            block = _parity(positive[:, sl], negative[:, sl])
            for key, value in block.items():
                name = "node/parity/" + key
                if name not in arrays:
                    arrays[name] = np.empty(n, dtype=value.dtype)
                arrays[name][sl] = value
        # Allocate even for a zero-pair graph, retaining the complete schema.
        for key in PARITY_FIELDS + CROSS_FIELDS:
            boolean = key in ("covariance_numerical_floor", "both_nodes_negative_pair_positive", "sign_mismatch_numerical_floor")
            arrays["pair/parity/" + key] = np.empty(len(pairs), dtype=bool if boolean else np.float64)
        for sl in _blocks(len(pairs), pair_chunk):
            i, j = pairs[sl].T
            pi, pj = np.asarray(positive[:, i], dtype=np.float64), np.asarray(positive[:, j], dtype=np.float64)
            mi, mj = np.asarray(negative[:, i], dtype=np.float64), np.asarray(negative[:, j], dtype=np.float64)
            ai, aj, bi, bj = (pi+mi)/2.0, (pj+mj)/2.0, (pi-mi)/2.0, (pj-mj)/2.0
            amp = np.maximum.reduce([np.max(np.abs(x), axis=0) for x in (pi,pj,mi,mj)])
            spread = 2.0 * np.maximum.reduce([np.ptp(x, axis=0) for x in (pi,pj,mi,mj)])
            out = _parity(pi-pj, mi-mj, ai-aj, bi-bj, amp, spread)
            ci = arrays["node/parity/cov_positive_negative"][i]
            cj = arrays["node/parity/cov_positive_negative"][j]
            va_i, va_j = arrays["node/parity/even_variance"][i], arrays["node/parity/even_variance"][j]
            vb_i, vb_j = arrays["node/parity/odd_variance"][i], arrays["node/parity/odd_variance"][j]
            cij, cji = _covariance(pi,mj), _covariance(pj,mi)
            ca, cb = _covariance(ai,aj), _covariance(bi,bj)
            out.update(node_i_cov_positive_negative=ci, node_j_cov_positive_negative=cj,
                       cov_positive_i_negative_j=cij, cov_positive_j_negative_i=cji,
                       node_i_even_variance=va_i, node_j_even_variance=va_j, cov_even_i_even_j=ca,
                       node_i_odd_variance=vb_i, node_j_odd_variance=vb_j, cov_odd_i_odd_j=cb,
                       cross_covariance_residual=out["cov_positive_negative"]-(ci+cj-cij-cji),
                       even_cancellation_residual=out["even_variance"]-(va_i+va_j-2.0*ca),
                       odd_cancellation_residual=out["odd_variance"]-(vb_i+vb_j-2.0*cb),
                       both_nodes_negative_pair_positive=(ci<0)&(cj<0)&(out["cov_positive_negative"]>0),
                       sign_mismatch_numerical_floor=arrays["node/parity/covariance_numerical_floor"][i] |
                            arrays["node/parity/covariance_numerical_floor"][j] | out["covariance_numerical_floor"])
            for key in ("cross_covariance_residual", "even_cancellation_residual", "odd_cancellation_residual"):
                _assert_identity(out[key], out["identity_error_budget"], key)
            for key, value in out.items():
                arrays["pair/parity/" + key][sl] = value
    node = {k:_summary(arrays["node/parity/"+k]) for k in PARITY_FIELDS}
    pair = {k:_summary(arrays["pair/parity/"+k]) for k in PARITY_FIELDS+CROSS_FIELDS}
    summary = dict(node=node, pair=pair, node_count=n, fixed_pair_count=len(pairs), observation_count=16,
                   denominator=15, pair_chunk=pair_chunk,
                   inferential_scope="Dependent fixed node pairs; no pair-as-independent-graph inference.",
                   ratio_pair_anti_to_iid=_ratio(pair["anti8_plugin"]["mean"],pair["iid8_plugin"]["mean"]),
                   ratio_node_anti_to_iid=_ratio(node["anti8_plugin"]["mean"],node["iid8_plugin"]["mean"]),
                   odd_cancellation_ratio=_ratio(pair["odd_variance"]["mean"],
                       None if not len(pairs) else pair["node_i_odd_variance"]["mean"]+pair["node_j_odd_variance"]["mean"]))
    return dict(arrays=arrays, summary=summary)


def midrank(raw):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1 or not np.isfinite(raw).all():
        raise ValueError("midrank needs a finite vector")
    if len(raw) < 2:
        return np.full(raw.shape, 0.5, dtype=np.float64)
    return (rankdata(raw, method="average")-1)/(len(raw)-1)


def _weight(rho, weight):
    if weight is None or not np.isfinite(weight) or not np.isfinite(rho) or abs(rho)>1 or not 0<=weight<=1:
        raise ValueError("Missing/invalid authenticated original-runtime weight")
    center = float(rho)*float(rho)
    if not np.nextafter(center, -np.inf) <= weight <= np.nextafter(center, np.inf):
        raise ValueError("Original-runtime weight lies outside the R09 one-ULP identity guard")
    return float(weight)


def head_stages(raw, geometry, head, weight):
    """Apply an entire FROZEN theta; never estimate rho/flip/fw/branches.

    An inactive stage stores an identity placeholder and has applicable=False.
    No refinement rank is calculated when the source head did not use it.
    Fallback placeholders cannot be presented as executed graph-head stages.
    """
    _float_array(raw, "raw")
    if raw.ndim != 1 or not len(raw):
        raise ValueError("raw must have nonempty shape [N]")
    n=len(raw)
    ref,degree,feature = (_float_array(geometry[k],k,(n,)).astype(np.float64,copy=False)
                          for k in ("reference","degree_rank","feature_anchor"))
    r=midrank(raw)
    active={key:True for key in STAGES[:-1]}
    stages=dict(raw=np.asarray(raw,dtype=np.float64).copy(),raw_rank=r)
    decision=head["decision"]
    if decision in ("reference_fallback","raw_fallback"):
        out=ref.copy() if decision=="reference_fallback" else r.copy()
        stages.update(oriented=r.copy(),premix=out.copy(),refinement_rank=out.copy(),adaptive=out)
        active.update(oriented=False,premix=False,refinement_rank=False)
    else:
        if decision not in ("keep","flip") or bool(head["flipped"]) != (decision=="flip"):
            raise ValueError("Invalid logged orientation decision")
        angular=head["reference_type"]=="angular"
        if head["reference_type"] not in ("angular","magnitude"):
            raise ValueError("Unregistered reference type")
        oriented=(midrank(-np.asarray(raw,dtype=np.float64)) if angular else 1-r) if head["flipped"] else r.copy()
        fw=float(head["feature_weight"])
        if not np.isfinite(fw) or not 0<=fw<=1:
            raise ValueError("Invalid frozen feature weight")
        if angular:
            if fw!=0:
                raise ValueError("Original angular head has no feature refinement")
            premix=.5*oriented+.5*ref
            refinement=premix.copy(); out=premix.copy(); active["refinement_rank"]=False
        else:
            rho=float(head["degree_agreement"])
            w=_weight(rho,weight)
            ds=1-degree if rho<0 else degree
            premix=(oriented+.05*ref+w*ds)/(1.05+w)
            if fw>0:
                refinement=midrank(premix)
                out=(1-fw)*refinement+fw*feature
            else:
                refinement=premix.copy(); out=premix.copy(); active["refinement_rank"]=False
        stages.update(oriented=oriented,premix=premix,refinement_rank=refinement,adaptive=out)
    if any(not np.isfinite(v).all() for v in stages.values()):
        raise FloatingPointError("Nonfinite original head replay")
    return dict(stages=stages,applicable=active,
                metadata=dict(decision=decision,flipped=bool(head.get("flipped",False)),
                              reference_type=head.get("reference_type"),weight=weight,
                              feature_weight=float(head.get("feature_weight",0.)),
                              inactive_stage_convention="identity placeholder; not executed; applicable=False"))


def _replay_check(replayed,saved):
    _float_array(saved,"saved",replayed.shape)
    if not np.allclose(replayed,saved,rtol=SCORE_RTOL,atol=SCORE_ATOL):
        raise ValueError("Original diagonal replay failed unchanged R09 score tolerance")
    return dict(max_abs=float(np.max(np.abs(replayed-saved))),
                bitwise=bool(replayed.dtype==saved.dtype and replayed.tobytes()==saved.tobytes()),
                rtol=SCORE_RTOL,atol=SCORE_ATOL)


def factorial_cells(raw0,raw1,score0,score1,geometry,theta0,theta1,w0,w1):
    """Return four whole-graph score cells and exact-byte original corners."""
    stages={"00":head_stages(raw0,geometry,theta0,w0),"10":head_stages(raw1,geometry,theta0,w0),
            "01":head_stages(raw0,geometry,theta1,w1),"11":head_stages(raw1,geometry,theta1,w1)}
    validation={"00":_replay_check(stages["00"]["stages"]["adaptive"],score0),
                "11":_replay_check(stages["11"]["stages"]["adaptive"],score1)}
    scores={"00":score0.copy(order="C"),"11":score1.copy(order="C"),
            "10":stages["10"]["stages"]["adaptive"].copy(),"01":stages["01"]["stages"]["adaptive"].copy()}
    return dict(scores=scores,validation=validation,applicable={k:v["applicable"] for k,v in stages.items()},new_cpu_vectors=2)


def factorial_decomposition(cells):
    """Algebra for PRECOMPUTED same-functional values, never AP of scores."""
    if set(cells)!={"00","10","01","11"}:
        raise ValueError("Four functional cells are required")
    a,b,c,d=(np.asarray(cells[k],dtype=np.float64) for k in ("00","10","01","11"))
    if len({x.shape for x in (a,b,c,d)})!=1 or any(not np.isfinite(x).all() for x in (a,b,c,d)):
        raise ValueError("Functional cells must be finite and shape matched")
    total,raw,head=d-a,b-a,c-a
    interaction=d-b-c+a
    return dict(total=total,raw_main=raw,head_main=head,interaction=interaction,
                symmetric_raw=raw+interaction/2.0,symmetric_head=head+interaction/2.0)


def pair_series(values,pairs,pair_chunk=8192):
    """Four actual MC margins, stable df=3 variance and six order comparisons."""
    _float_array(values,"values")
    if values.ndim!=2 or values.shape[0]!=4 or values.shape[1]<1:
        raise ValueError("values must have shape [4,N]")
    _pairs(pairs,values.shape[1],pair_chunk)
    m=len(pairs)
    out=dict(margin=np.empty((4,m),dtype=np.float64),mean=np.empty(m),variance=np.empty(m),
             sign=np.empty((4,m),dtype=np.int8),order_disagreement=np.empty((6,m),dtype=bool),
             tie_transition=np.empty((6,m),dtype=bool),strict_flip=np.empty((6,m),dtype=bool),
             moment_error_budget=np.empty(m),variance_numerical_floor=np.empty(m,dtype=bool))
    for sl in _blocks(m,pair_chunk):
        i,j=pairs[sl].T
        vi,vj=values[:,i].astype(np.float64),values[:,j].astype(np.float64)
        margin=vi-vj; mean,center=_center(margin);var=_second(center,center)
        sign=np.sign(margin).astype(np.int8)
        amplitude=np.maximum(np.max(abs(vi),axis=0),np.max(abs(vj),axis=0))
        spread=2.0*np.maximum(np.ptp(vi,axis=0),np.ptp(vj,axis=0))
        budget=_budgets(amplitude,spread)[1]
        out["margin"][:,sl]=margin;out["mean"][sl]=mean;out["variance"][sl]=var;out["sign"][:,sl]=sign
        out["moment_error_budget"][sl]=budget;out["variance_numerical_floor"][sl]=var<=budget
        for k,(a,b) in enumerate(REPLICATE_COMPARISONS):
            out["order_disagreement"][k,sl]=sign[a]!=sign[b]
            out["tie_transition"][k,sl]=(sign[a]==0)!=(sign[b]==0)
            out["strict_flip"][k,sl]=sign[a]*sign[b]==-1
    return out


def analyze_group(positive,negative,pairs,raw_by_arm,score_by_arm,fixed_by_arm,
                  heads_by_arm,weights_by_arm,geometry,pair_chunk=8192):
    """Whole-group API. Returns arrays, summary, head_validation, cross_scores.

    Three matrix mappings contain ARMS -> [4,N]; the head/weight mappings
    contain ARMS -> four original head dicts/transported scalar witnesses.
    positive/negative contain [16,N], ordered rep0..3 then E0..E3.
    Flat cross_scores keys: candidate/repR/{00,10,01,11}. Original corners
    preserve their dtype and bytes; only 10/01 are new CPU readout vectors.
    """
    n=positive.shape[1] if isinstance(positive,np.ndarray) and positive.ndim==2 else 0
    for mapping in (raw_by_arm,score_by_arm,fixed_by_arm,heads_by_arm,weights_by_arm):
        if set(mapping)!=set(ARMS):raise ValueError("Every mapping must contain exactly ARMS")
    for mapping in (raw_by_arm,score_by_arm,fixed_by_arm):
        for arm in ARMS:_float_array(mapping[arm],arm,(4,n))
    for mapping in (heads_by_arm,weights_by_arm):
        if any(len(mapping[arm])!=4 for arm in ARMS):raise ValueError("Four heads/weights required per arm")
    base=parity_statistics(positive,negative,pairs,pair_chunk)
    arrays,summary=base["arrays"],base["summary"]
    stage_values={};applicable={};validation=[];cross_scores={}
    for arm in ARMS:
        stages={key:[] for key in STAGES}; flags={key:[] for key in STAGES}
        for rep in range(4):
            result=head_stages(raw_by_arm[arm][rep],geometry,heads_by_arm[arm][rep],weights_by_arm[arm][rep])
            check=_replay_check(result["stages"]["adaptive"],score_by_arm[arm][rep])
            validation.append(dict(arm=arm,replicate=rep,**check,applicable=result["applicable"]))
            result["stages"]["adaptive"]=score_by_arm[arm][rep]
            result["stages"]["fixed"]=fixed_by_arm[arm][rep]
            result["applicable"]["fixed"]=True
            for key in STAGES:
                stages[key].append(result["stages"][key]);flags[key].append(result["applicable"][key])
        stage_values[arm]={key:np.stack(rows) for key,rows in stages.items()}
        applicable[arm]={key:np.asarray(rows,dtype=bool) for key,rows in flags.items()}
        for stage in STAGES:
            arrays["stage/applicable/"+arm+"/"+stage]=applicable[arm][stage]
            result=pair_series(stage_values[arm][stage],pairs,pair_chunk)
            prefix="pair/actual/"+arm+"/"+stage+"/" if stage in ("raw","adaptive","fixed") else "pair/stage/"+arm+"/"+stage+"/"
            for key,value in result.items():
                if stage in ("raw","adaptive","fixed") or key in ("margin","sign"):
                    arrays[prefix+key]=value
        # Pipeline edges are explicit; fixed-head is a parallel comparison.
        transitions=(("raw","raw_rank","always"),("raw_rank","oriented","always"),
                     ("oriented","premix","always"),("premix","refinement_rank","always"),
                     ("refinement_rank","adaptive","always"),("premix","adaptive","no_refinement"),
                     ("raw_rank","adaptive","fallback"),("adaptive","fixed","parallel"))
        for left,right,rule in transitions:
            def signs(stage):
                typ="actual" if stage in ("raw","adaptive","fixed") else "stage"
                return arrays["pair/"+typ+"/"+arm+"/"+stage+"/sign"]
            valid=applicable[arm][left]&applicable[arm][right]
            if rule=="no_refinement":valid &= ~applicable[arm]["refinement_rank"]
            if rule=="fallback":valid &= ~applicable[arm]["oriented"]
            prefix="pair/transition/"+arm+"/"+left+"_to_"+right+"/"
            arrays[prefix+"applicable"]=valid
            arrays[prefix+"order_changed"]=signs(left)!=signs(right)
    for candidate in CANDIDATES:
        for stage in STAGES:
            typ="actual" if stage in ("raw","adaptive","fixed") else "stage"
            key=lambda a:"pair/"+typ+"/"+a+"/"+stage+"/sign"
            prefix="pair/compare/"+candidate+"/"+stage+"/"
            arrays[prefix+"order_changed"]=arrays[key(candidate)]!=arrays[key(ARMS[0])]
            arrays[prefix+"applicable"]=applicable[candidate][stage]&applicable[ARMS[0]][stage]
        raw_change=arrays["pair/compare/"+candidate+"/raw/order_changed"]
        final_change=arrays["pair/compare/"+candidate+"/adaptive/order_changed"]
        for name,mask in (("raw_changed_final_unchanged",raw_change&~final_change),
                          ("raw_unchanged_final_changed",~raw_change&final_change),
                          ("both_changed",raw_change&final_change),("neither_changed",~raw_change&~final_change)):
            arrays["pair/compare/"+candidate+"/"+name]=mask
        cells={key:[] for key in ("00","10","01","11")}
        for rep in range(4):
            result=factorial_cells(raw_by_arm[ARMS[0]][rep],raw_by_arm[candidate][rep],
                score_by_arm[ARMS[0]][rep],score_by_arm[candidate][rep],geometry,
                heads_by_arm[ARMS[0]][rep],heads_by_arm[candidate][rep],
                weights_by_arm[ARMS[0]][rep],weights_by_arm[candidate][rep])
            for cell,value in result["scores"].items():
                cross_scores[candidate+"/rep"+str(rep)+"/"+cell]=value
                cells[cell].append(value)
        sign0=None
        for cell in ("00","10","01","11"):
            result=pair_series(np.stack(cells[cell]),pairs,pair_chunk)
            prefix="pair/counterfactual/"+candidate+"/"+cell+"/"
            arrays[prefix+"margin"]=result["margin"];arrays[prefix+"sign"]=result["sign"]
            if cell=="00":sign0=result["sign"]
            arrays[prefix+"disagreement_with_00"]=result["sign"]!=sign0
    summary.update(schema_version=1,arms=list(ARMS),stages=list(STAGES),replicate_comparisons=[list(x) for x in REPLICATE_COMPARISONS],
                   new_cpu_counterfactual_vectors=16,new_model_forwards=0,new_fits=0,labels_read=False,
                   original_diagonal_vectors_referenced=12,logical_factorial_tables=8,
                   counterfactual_arithmetic="Canonical local float64 original expression with transported theta; original corners preserved.",
                   inactive_stage_convention="Identity placeholder, applicable=False; never an executed stage.",
                   actual={},comparisons={})
    for arm in ARMS:
        for stage in ("raw","adaptive","fixed"):
            prefix="pair/actual/"+arm+"/"+stage+"/"
            summary["actual"][arm+"/"+stage]={key:_summary(arrays[prefix+key]) for key in
                ("variance","order_disagreement","tie_transition","strict_flip","variance_numerical_floor")}
    for candidate in CANDIDATES:
        summary["comparisons"][candidate]={key:_summary(arrays["pair/compare/"+candidate+"/"+key]) for key in
            ("raw_changed_final_unchanged","raw_unchanged_final_changed","both_changed","neither_changed")}
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("Nonfinite R10 diagnostic array")
    return dict(arrays=arrays,summary=summary,head_validation=validation,cross_scores=cross_scores)
