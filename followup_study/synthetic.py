"""Controlled context experiments on two graph-generating mechanisms."""

import argparse
from csv import DictWriter
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import sparse

from stats import ROOT, metrics, read_json, sha, write_json

DEFAULT = dict(pi=.08, minority=.30, beta=.10, delta=3., sigma=1., eta=.10)
PARAMETERS = ("pi", "minority", "beta", "delta", "sigma", "eta")
METHODS = ("global", "oracle_community", "community", "neighbor", "shuffled_context")


def grid(mode):
    if mode == "pilot":
        for pi, minority, beta in product((.05, .12), (.20, .38), (.08, .28)):
            yield dict(DEFAULT, pi=pi, minority=minority, beta=beta)
    elif mode == "formal":
        yield DEFAULT
        for pi, minority, beta in product((.04, .08, .16), (.15, .30, .43), (.02, .10, .40)):
            point = dict(DEFAULT, pi=pi, minority=minority, beta=beta)
            if point != DEFAULT:
                yield point
        for axis, levels in (("delta", (0., 1., 5.)), ("sigma", (.5, 2.)), ("eta", (0., .25, .45))):
            for value in levels:
                yield dict(DEFAULT, **{axis: value})
    elif mode == "boundary":
        for beta, eta, delta in product((.25, .35, .48), (.35, .49), (1.5, 3.)):
            yield dict(DEFAULT, beta=beta, eta=eta, delta=delta)
    else:
        yield read_json(ROOT/"p1_amendment.json")["configuration"]


def fixture(mechanism, seed, p, n=630):
    rng = np.random.default_rng(seed)
    d = 5
    rare = int(n * .07)
    small = int(n * p["minority"])
    c = rng.permutation(np.repeat(np.arange(3), [n - small - rare, small, rare]))
    qmat = c[:, None] == c[None, :]
    ii, jj = np.triu_indices(n, 1)
    same = qmat[ii, jj]
    predisposition = rng.lognormal(0, .65, n).clip(.25, 3.) if mechanism == "degree_corrected" else np.ones(n)
    probs = predisposition[ii] * predisposition[jj]
    choice = []
    edges = n * 10
    for common, count in ((True, int(edges*(1-p["beta"]))), (False, edges-int(edges*(1-p["beta"])))):
        pool = np.flatnonzero(same == common)
        weights = probs[pool]
        choice.append(rng.choice(pool, count, replace=False, p=weights/weights.sum()))
    links = np.concatenate(choice)
    adj = sparse.csr_matrix((np.ones(len(links)*2), (np.r_[ii[links], jj[links]], np.r_[jj[links], ii[links]])),
                            shape=(n,n))
    mask = np.zeros(n, bool)
    mask[rng.permutation(n)[:int(n*.58)]] = True
    centers = np.zeros((3, d))
    centers[0, 0], centers[1, 0], centers[2, 1] = -p["delta"]/2, p["delta"]/2, 1.5*p["delta"]
    noise = rng.normal(size=(n, d)) * p["sigma"]
    if mechanism == "degree_corrected":
        noise = noise @ np.array([[1,.45,0,0,0],[0,.8,0,0,0],[0,0,.85,.35,0],[0,0,0,.7,0],[0,0,0,0,1.]])
        noise *= np.where(c==1, 1.30, .85)[:, None]
    x = centers[c] + noise
    kinds = np.zeros(n, int)
    for support, rate in ((True, p["eta"]), (False, p["pi"])):
        eligible = np.flatnonzero((mask == support) & (c < 2))
        chosen = rng.choice(eligible, max(4, round(len(eligible)*rate)), replace=False) if rate else np.array([],int)
        switched, shifted = np.array_split(chosen, 2)
        x[switched] += centers[1-c[switched]] - centers[c[switched]]
        x[shifted, 2] += p["sigma"]*2.8
        kinds[switched], kinds[shifted] = 1, 2
    return x, c, centers, mask, kinds, adj


def inferred(adj, seed):
    graph = nx.from_scipy_sparse_array(adj)
    communities = nx.community.louvain_communities(graph, seed=seed, resolution=1.0)
    group = np.zeros(adj.shape[0], dtype=int)
    for i, members in enumerate(communities):
        group[list(members)] = i
    return group


def group_mean(x, mask, c, default):
    pred = np.broadcast_to(default, x.shape).copy()
    for i in np.unique(c):
        rows = (c == i) & mask
        if rows.any():
            pred[c == i] = x[rows].mean(0)
    return pred


def neighbor_mean(adj, x, mask, default):
    denom = adj @ mask.astype(float)
    return np.divide(adj @ (x*mask[:,None]), denom[:,None], out=np.broadcast_to(default,x.shape).copy(),
                     where=denom[:,None]>0)


def one(mechanism, seed, p):
    x, c, centers, mask, kinds, adj = fixture(mechanism, seed, p)
    train, test = np.flatnonzero(mask), np.flatnonzero(~mask)
    default = x[mask].mean(0)
    pred_c = inferred(adj, seed)
    conditional = group_mean(x, mask, pred_c, default)
    randomized = conditional.copy()
    gen = np.random.default_rng(seed + 674253)
    randomized[test] = conditional[gen.permutation(test)]
    randomized[train] = conditional[gen.permutation(train)]
    bound = ((adj.tocoo().row < adj.tocoo().col) & (c[adj.tocoo().row] != c[adj.tocoo().col])).sum()
    records = []
    preds = (np.broadcast_to(default,x.shape), group_mean(x,mask,c,default), conditional,
             neighbor_mean(adj,x,mask,default), randomized)
    ground = x - centers[c]
    common_normal = ~mask & (kinds==0) & (c<2)
    rare_normal = ~mask & (c==2)
    for name, prediction in zip(METHODS,preds):
        residual = x-prediction
        scores = np.sum(residual**2,axis=1)
        classes = kinds[test]
        all_metrics = metrics(classes>0,scores[test])
        mismatch = np.isin(classes,(0,1))
        shift = np.isin(classes,(0,2))
        threshold = np.quantile(scores[common_normal],.95)
        rare_fpr = 100*np.mean(scores[rare_normal]>threshold)
        rare_fpr_unsup = 100*np.mean(scores[rare_normal]>np.quantile(scores[mask],.95))
        means = [prediction[(~mask)&(c==k)].mean(0) for k in (0,1,2)]
        ref_sep = np.linalg.norm(means[0]-means[1])
        cov_error = np.linalg.norm(np.cov(residual[common_normal],rowvar=False) -
                                   np.cov(ground[common_normal],rowvar=False))
        row = dict(mechanism=mechanism, graph_seed=seed, arm=name, **p, **all_metrics,
                   context_mismatch_auroc=metrics(classes[mismatch]==1,scores[test][mismatch])["auroc"],
                   context_shift_auroc=metrics(classes[shift]==2,scores[test][shift])["auroc"],
                   rare_fpr=rare_fpr, rare_fpr_unsup=rare_fpr_unsup,
                   reference_rmse=np.mean((centers[c][~mask]-prediction[~mask])**2)**.5,
                   conditional_covariance_error=cov_error, center_separation=ref_sep,
                   observed_beta=bound/(adj.nnz/2),
                   normal_score_mean=float(scores[common_normal].mean()),
                   mismatch_score_mean=float(scores[(~mask)&(kinds==1)].mean()),
                   shift_score_mean=float(scores[(~mask)&(kinds==2)].mean()))
        records.append(row)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot","formal","boundary","confirmation"))
    args = p.parse_args()
    protocol = read_json(ROOT/"protocol.json")
    seeds = (read_json(ROOT/"p1_amendment.json")["independent_seeds"] if args.mode=="confirmation"
             else protocol[f"P1_{args.mode}_seeds"])
    dest = ROOT/"results"/f"synthetic_{args.mode}.csv"
    dest.parent.mkdir(parents=True,exist_ok=True)
    points = list(grid(args.mode))
    with dest.open("w",encoding="utf8",newline="") as fp:
        writer = None
        for mechanism, p, seed in product(("sbm","degree_corrected"), points,seeds):
            rows = one(mechanism,seed,p)
            if writer is None:
                writer=DictWriter(fp,fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
    write_json(dest.with_suffix(".json"),dict(groups=len(points)*len(seeds)*2,
               algorithms=list(METHODS), sha256=sha(dest), protocol_sha256=sha(ROOT/"protocol.json"),
               versions=dict(networkx=nx.__version__,numpy=np.__version__)))


if __name__=="__main__":
    main()
