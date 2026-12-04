"""Publish P3 step-size, matching and pollution plots."""

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from stats import ROOT, read_json


RESULTS=ROOT/"results"
FIGURES=ROOT/"figures"
BLUE="#1d5e93"
ORANGE="#a6552c"
GRAY="#738692"
mpl.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","legend.frameon":False,"grid.alpha":.18})


def add_interval(ax,x,entry,color,label):
    center=np.array([c["mean"] for c in entry])
    lower=np.array([c["low"] for c in entry])
    upper=np.array([c["high"] for c in entry])
    ax.errorbar(x,center,yerr=(center-lower,upper-center),color=color,fmt="o-",capsize=3,label=label)


def real():
    data=read_json(RESULTS/"p3_real_decision.json")["real_results"]["holdout"]
    fig,ax=plt.subplots(1,3,figsize=(12.7,3.8),layout="constrained")
    steps=(1,5,20)
    pos=np.arange(len(steps))
    for color,arm,label in ((BLUE,"combined","Correct context"),(ORANGE,"unconditional","Unconditional"),
                            (GRAY,"shuffled_inference","Shuffled context")):
        ys=[data["moments"][f"{arm}_k{k}"]["sliced_w2"] for k in steps]
        ax[0].plot(pos,ys,"o-",color=color,label=label)
    ax[0].set(title="Conditional distribution fit",ylabel="Within-cohort sliced W₂")
    ax[0].legend(fontsize=8)
    for i,metric in enumerate(("auroc","ap"),start=1):
        for color,baseline,label in ((BLUE,"community","vs community centroid"),(ORANGE,"shuffled_inference","vs shuffled context")):
            cases=[]
            for k in steps:
                arm=f"{baseline}_k{k}" if baseline=="shuffled_inference" else baseline
                cases.append(data["contrasts"][f"combined_k{k}_vs_{arm}"]["geometry_fixed"][metric]["macro"])
            add_interval(ax[i],pos,cases,color,label)
        ax[i].axhline(0,color=GRAY,lw=1,ls="--")
        ax[i].axhline(.5,color=GRAY,lw=1,ls=":")
        ax[i].set(title=f"Frozen geometry head · {metric.upper()}",ylabel="Paired difference (pp)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set(xticks=pos,xticklabels=steps,xlabel="Euler steps")
        a.grid(axis="y")
    fig.suptitle("P3 · Reference fidelity and anomaly ranking across three held-out graphs",fontsize=14)
    fig.text(.5,-.03,"Flickr, Tolokers and Questions · Five training seeds and three inference seeds. Error bars are paired 95% intervals.",ha="center",fontsize=9)
    fig.savefig(FIGURES/"p3_real_fidelity_vs_ranking.png",dpi=240,bbox_inches="tight",pad_inches=.17)
    plt.close(fig)


def synthetic():
    data=pd.read_csv(RESULTS/"p3_pollution_intervals.csv")
    data=data[(data.beta==.1)&(data.step==20)&(data.baseline=="neighbor1")]
    fig,ax=plt.subplots(1,2,figsize=(9.3,3.6),layout="constrained")
    for a,metric,title in zip(ax,("mismatch_auroc","rare_fpr"),("Context mismatch AUROC","Rare-normal false positives")):
        for color,mech,label in ((BLUE,"sbm","SBM"),(ORANGE,"degree_corrected","Degree-corrected SBM")):
            d=data[(data.mechanism==mech)&(data.metric==metric)].sort_values("eta")
            a.plot(d.eta*100,d["mean"],"o-",color=color,label=label)
            a.fill_between(d.eta*100,d.low,d.high,color=color,alpha=.13)
        a.axhline(0,color=GRAY,lw=1,ls="--")
        a.set(title=title,xlabel="Support contamination (%)",ylabel="20-step flow minus neighbor mean (pp)")
        a.grid(axis="y")
    ax[0].legend(fontsize=8)
    fig.suptitle("P3 · Contaminated supports and rare-normal risk on controlled graphs",fontsize=14)
    fig.text(.5,-.03,"Cross-community edges = 10%. Ten independent graph seeds per setting. Paired bootstrap 95% intervals.",ha="center",fontsize=9)
    fig.savefig(FIGURES/"p3_synthetic_pollution.png",dpi=240,bbox_inches="tight",pad_inches=.17)
    plt.close(fig)


if __name__=="__main__":
    FIGURES.mkdir(exist_ok=True)
    real()
    synthetic()
