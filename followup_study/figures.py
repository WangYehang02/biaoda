"""Generate publication-sized mechanism and evaluation figures from frozen CSVs."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from stats import ROOT, read_json

P = ROOT/"results"
OUT = ROOT/"figures"
COLORS = {"sbm":"#1d5e93","degree_corrected":"#a6552c", "euclidean":"#1d5e93","mahalanobis":"#a6552c"}
LAB = {"sbm":"SBM","degree_corrected":"Degree-corrected SBM"}
mpl.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","figure.facecolor":"white","axes.labelcolor":"#1a2831",
                     "grid.alpha":.18,"legend.frameon":False})


def save(fig,name):
    fig.savefig(OUT/f"{name}.png",dpi=260,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def synthetic():
    f=pd.read_csv(P/"synthetic_intervals.csv")
    f=f[(f["mode"]=="formal") &(f.arm=="neighbor") &(f.pi==.08) &(f.minority==.30)
        &(f.delta==3) &(f.sigma==1) &(f.eta==.1)]
    fig,axs=plt.subplots(1,2,figsize=(10.0,3.8),layout="constrained")
    for ax,metric,title in zip(axs,("context_mismatch_auroc","rare_fpr"),("Context mismatch detection","Rare-normal false positives")):
        for m,g in f[f.metric==metric].groupby("mechanism"):
            g=g.sort_values("beta")
            ax.plot(g.beta*100,g["mean"],marker="o",label=LAB[m],color=COLORS[m])
            ax.fill_between(g.beta*100,g.low,g.high,color=COLORS[m],alpha=.11)
        ax.axhline(0,color="#738692",ls="--",lw=1)
        ax.set(title=title,xlabel="Cross-community edges (%)",
               ylabel="One-hop minus global (percentage points)")
        ax.grid(axis="y")
    axs[0].legend(loc="best")
    fig.suptitle("Graph context helps when graph neighborhoods preserve community identity",fontsize=14,fontweight="bold")
    fig.text(.5,-.025,"Paired means and 95% bootstrap intervals, ten graph seeds per setting. 2026-11-28.",ha="center",fontsize=9)
    save(fig,"p1_context_boundaries")


def theory():
    a=pd.read_csv(P/"theory_A.csv")
    b=pd.read_csv(P/"theory_B.csv")
    c=pd.read_csv(P/"theory_C.csv")
    fig,axs=plt.subplots(1,3,figsize=(13,3.8),layout="constrained")
    for ratio,g in a.groupby("a_over_sigma"):
        axs[0].plot(g.eta*100,g.exact_auc*100,label=f"a/σ = {ratio:g}")
        axs[0].scatter(g.eta*100,g.conditional_auc*100,s=10)
    axs[0].axhline(50,ls="--",color="#738692",lw=1)
    axs[0].set(title="A   Contextual identifiability",xlabel="Support contamination (%)",ylabel="AUROC (%)")
    axs[0].legend()
    for m,g in b.groupby("metric"):
        axs[1].plot(g.reference_offset,g.auc*100,marker="o",color=COLORS[m],label=m.capitalize())
    axs[1].set(title="B   Ranking under mean error",xlabel="Reference offset (feature units)",ylabel="AUROC (%)")
    axs[1].legend()
    for ev,g in c[c.context==0].groupby("eigenvalue"):
        axs[2].semilogx(g.steps,g.exact_ratio*100,marker="o",label=f"λ = {ev:g}")
    axs[2].set(title="C   Conditional Euler shrinkage",xlabel="Euler time steps",ylabel="Retained variance (%)")
    axs[2].legend()
    for ax in axs:
        ax.grid(axis="y")
    fig.suptitle("Reference error, contamination, and finite-step variance",fontsize=14,fontweight="bold")
    fig.text(.5,-.025,"Exact Gaussian formulas and Monte Carlo checks. Controlled simulations, 2026-11-28.",ha="center",fontsize=9)
    save(fig,"p4_theory_checks")


def held_out(path):
    record=read_json(path)
    cases=record["complex_minus_simple"]
    fig,axs=plt.subplots(1,2,figsize=(10.6,3.7),layout="constrained")
    layers=("q","s","geometry_fixed","geometry_adaptive")
    titles=("Decoder q","Smoothed s","Frozen head o","Adaptive head o")
    for ax,metric in zip(axs,("auroc","ap")):
        rows=[cases[layer][metric]["macro"] for layer in layers]
        center=np.array([r["mean"] for r in rows])
        low=np.array([r["low"] for r in rows])
        high=np.array([r["high"] for r in rows])
        ax.errorbar(center,np.arange(4),xerr=(center-low,high-center),fmt="o",color="#1d5e93",capsize=4)
        ax.axvline(0,linestyle="--",color="#738692",lw=1)
        ax.axvline(.5,linestyle=":",color="#a6552c",lw=1)
        ax.set_yticks(np.arange(4),titles)
        ax.set(title=metric.upper(),xlabel="Gaussian minus simple reference (percentage points)")
        ax.invert_yaxis()
    fig.suptitle("Frozen model comparison across held-out graphs",fontsize=14,fontweight="bold")
    fig.text(.5,-.025,"Graph and paired training seed bootstrap (95% interval), four graphs × five seeds. 2026-11-28.",ha="center",fontsize=9)
    save(fig,"p2_held_out_gate")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    synthetic()
    theory()
    candidate=P/"p2_held_out_decision.json"
    if candidate.is_file():
        held_out(candidate)
