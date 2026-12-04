"""Quantify support-neighborhood residual value and frozen evaluation costs."""

import pandas as pd

from evaluate_real import base_arm, compare
from stats import ROOT, read_json, write_json


def main():
    result=ROOT/"results"
    reports={}
    for cohort in ("development","held_out"):
        prefix=f"p2_{cohort}"
        rows=pd.read_csv(result/f"{prefix}_per_seed.csv")
        rows["arm"]=rows.arm.map(base_arm)
        f=rows.groupby(["dataset","seed","arm","layer"])[["auroc","ap"]].mean()
        costs={}
        for dataset in rows.dataset.unique():
            times,mem=[],[]
            for seed in (0,1,2,3,42):
                record=read_json(result/"real"/f"{dataset}_s{seed}"/"p2"/"receipt.json")
                times.append(record["seconds"])
                mem.append(record["peak_cuda_mib"])
            costs[dataset]=dict(mean_seconds=sum(times)/len(times),max_allocated_mib=max(mem))
        reports[cohort]=dict(residual_mlp=compare(f,"mlp_combined_residual","mlp_combined"),
                             residual_gaussian=compare(f,"gauss_full_combined_residual","gauss_full_combined"),
                             costs=costs)
    write_json(result/"p2_reference_diagnostics.json",reports)


if __name__=="__main__":
    main()
