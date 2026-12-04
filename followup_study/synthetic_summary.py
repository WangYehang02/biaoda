"""Publish paired synthetic results and the independent P1 gate."""

import pandas as pd

from stats import ROOT, interval, read_json, sha, write_json
from synthetic import DEFAULT, PARAMETERS


def compare(data,arm,base,column):
    pairs=data.pivot(index="graph_seed",columns="arm",values=column)
    return interval((pairs[arm]-pairs[base]).to_numpy())


def main():
    p=ROOT/"results"
    gate=read_json(ROOT/"protocol.json")["P1_gate"]
    formal=pd.read_csv(p/"synthetic_formal.csv")
    center=formal[(formal[list(PARAMETERS)]==pd.Series(DEFAULT)).all(axis=1)]
    confirmation=pd.read_csv(p/"synthetic_confirmation.csv")
    matrix={}
    for name,candidate,data in (("formal",gate["candidate"],center),
                                ("confirmation","neighbor",confirmation)):
        details={}
        for mechanism,rows in data.groupby("mechanism"):
            auc=compare(rows,candidate,"global",gate["primary_metric"])
            rare=compare(rows,candidate,"global","rare_fpr")
            passed=auc["mean"]>=gate["min_gain_pp"] and auc["low"]>0 and rare["high"]<=gate["rare_fpr_upper_delta_pp"]
            details[mechanism]=dict(passed=passed,mismatch_delta=auc,rare_fpr_delta=rare,
                                    ap_delta=compare(rows,candidate,"global","ap"),
                                    shift_delta=compare(rows,candidate,"global","context_shift_auroc"),
                                    metrics=rows.groupby("arm")[["auroc","ap","pr_auc","rare_fpr",
                                         "reference_rmse","context_mismatch_auroc","context_shift_auroc"]].mean()
                                    .to_dict(orient="index"))
        matrix[name]=dict(candidate=candidate, details=details,
                          decision="GO" if all(r["passed"] for r in details.values()) else "NO-GO")
    output=[]
    for mode in ("formal","boundary"):
        data=pd.read_csv(p/f"synthetic_{mode}.csv")
        cols=["mechanism",*PARAMETERS]
        for settings,rows in data.groupby(cols):
            pars=dict(zip(cols,settings))
            for arm in ("oracle_community","community","neighbor","shuffled_context"):
                for metric in ("auroc","ap","context_mismatch_auroc","context_shift_auroc","rare_fpr",
                               "rare_fpr_unsup","reference_rmse","conditional_covariance_error"):
                    output.append(dict(mode=mode,arm=arm,metric=metric,**pars,
                                       **compare(rows,arm,"global",metric)))
    pd.DataFrame(output).to_csv(p/"synthetic_intervals.csv",index=False)
    matrix["amendment_sha256"]=sha(ROOT/"p1_amendment.json")
    matrix["p2_decision"]=matrix["confirmation"]["decision"]
    write_json(p/"p1_synthetic_gate.json",matrix)
    print(matrix["formal"]["decision"],matrix["confirmation"]["decision"])


if __name__=="__main__":
    main()
