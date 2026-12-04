"""Check frozen lightweight shrinkage in the earlier synthetic failure regimes."""

import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"followup_study"))
from stats import read_json, metrics, sha, write_json
from synthetic import DEFAULT, fixture
from ugr import references


def main():
    settings=read_json(ROOT/"protocol.json")
    cfg=settings["b_synthetic"]
    tau=settings["primary_ugr"]["tau"]
    lamb=settings["primary_ugr"]["lambda"]
    gamma=settings["agreement_diagnostic_gamma"]
    rows=[]
    for mechanism, block, seed in product(cfg["mechanisms"],cfg["settings"],cfg["seeds"]):
        p=dict(DEFAULT,**{k:v for k,v in block.items() if k!="name"})
        x,c,centers,mask,kinds,A=fixture(mechanism,seed,p)
        x=x.astype(np.float32)
        g,l,coefs,count,v=references(A,x,mask,tau,lamb,gamma)
        common=~mask & (kinds==0)&(c<2)
        rare=~mask & (c==2)
        q=~mask
        for name,a in coefs.items():
            ref=g+(l-g)*a[:,None]
            score=((x-ref)**2).mean(1)
            mis=q & np.isin(kinds,(0,1))
            shift=q & np.isin(kinds,(0,2))
            rows.append(dict(mechanism=mechanism,setting=block["name"],seed=seed,arm=name,
                **metrics(kinds[q]>0,score[q]),
                mismatch_auroc=metrics(kinds[mis]>0,score[mis])["auroc"],
                shift_auroc=metrics(kinds[shift]>0,score[shift])["auroc"],
                rare_fpr=100*float((score[rare]>np.quantile(score[mask],.95)).mean()),
                common_fpr=100*float((score[common]>np.quantile(score[mask],.95)).mean()),
                rare_fpr_at_common_p95=100*float((score[rare]>np.quantile(score[common],.95)).mean()),
                center_rmse=float(np.mean((ref[q]-centers[c[q]])**2)**.5),
                mean_alpha=float(a[q].mean()),rare_alpha=float(a[rare].mean()),common_alpha=float(a[common].mean())))
    out=ROOT/"results"/"b_synthetic.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    write_json(out.with_suffix(".json"),dict(groups=len(rows)//7,predictions_sha256=sha(out),
                protocol_sha256=sha(ROOT/"protocol.json"),reference_code_sha256=sha(ROOT/"ugr.py")))


if __name__=="__main__":
    main()
