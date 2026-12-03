"""Draw the project overview and the measured error comparison with Matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT/"assets"
INK = "#142e38"
TEAL = "#087c73"
GRAY = "#657983"
PAPER = "#f7f7f1"


def overview():
    ASSETS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.patch.set_facecolor(PAPER)
    ax.set(xlim=(0,12),ylim=(0,5.2))
    ax.axis("off")
    ax.text(.3,4.8,"Can one dataset predict another’s loss?",size=23,weight="bold",color=INK)
    ax.text(.3,4.32,"A clean training table supplies a signature. Source experiments supply the damage estimates.",size=12,color=GRAY)
    cards=[(.3,2.27,3.3, "Known datasets", "Fit a model per source.\nMeasure nine accuracy drops."),
           (.3,.49,3.3, "New dataset", "Read four statistics from\nclean training features."),
           (4.35,1.38,3.25, "Forecast the loss", "Compare equal weighting,\nsimilarity weighting and\nthe nearest source."),
           (8.48,1.38,3.15, "Score the forecast", "Save predictions first.\nMeasure target losses and\ncompare absolute errors.")]
    for x,y,w,title,body in cards:
        ax.add_patch(FancyBboxPatch((x,y),w,1.46,boxstyle="round,pad=.07,rounding_size=.12",
                                    facecolor="white",edgecolor="#b2c5c2",linewidth=1.3))
        ax.text(x+.15,y+1.1,title,fontsize=14,weight="bold",color=INK)
        ax.text(x+.15,y+.85,body,fontsize=10.5,va="top",color=INK,linespacing=1.2)
    for x,y,xx,yy in [(3.64,3,4.26,2.43),(3.64,1.22,4.26,1.82),(7.68,2.1,8.37,2.1)]:
        ax.annotate("",xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle="->",lw=2,color=TEAL))
    fig.savefig(ASSETS/"workflow.png",dpi=155,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def comparison(summary):
    frame=pd.read_csv(summary)
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    fig.patch.set_facecolor(PAPER)
    names=frame.loc[frame.model=="logistic"].sort_values("pooled").name.tolist()
    for ax,model,title in zip(axes,["logistic","forest"],["Logistic regression","Random forest"]):
        data=frame[frame.model==model].set_index("name").loc[names]
        ax.set_facecolor(PAPER)
        for j,(_,row) in enumerate(data.iterrows()):
            ax.plot([row.pooled,row.weighted],[j,j],color="#a9b9b6",lw=1.8)
        ax.scatter(data.pooled,range(len(data)),facecolors="white",edgecolors=GRAY,s=58,label="Equal weights",zorder=3)
        ax.scatter(data.weighted,range(len(data)),color=TEAL,marker="|",s=130,linewidth=2.2,label="Similarity weights",zorder=4)
        ax.set_title(title,loc="left",fontweight="bold",color=INK)
        ax.set_xlabel("Mean absolute error (percentage points)")
        ax.set_yticks(range(len(names)),names)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["right","top","left"]].set_visible(False)
    axes[0].legend(loc="upper center",bbox_to_anchor=(1,-.22),ncol=2,frameon=False)
    fig.suptitle("Forecast error on eight held-out datasets",fontweight="bold",size=17,color=INK)
    fig.tight_layout()
    fig.savefig(ASSETS/"held-out-errors.png",dpi=155,bbox_inches="tight")
    plt.close(fig)


def damage_curves(path):
    frame=pd.read_csv(path)
    aggregate=(frame.groupby(["model","id","family","rate"])["drop"].mean()
               .groupby(["model","family","rate"]).mean().reset_index())
    fig,axes=plt.subplots(1,2,figsize=(10,4.65),sharey=True)
    fig.patch.set_facecolor(PAPER)
    for ax,model,title in zip(axes,["logistic","forest"],["Logistic regression","Random forest"]):
        ax.set_facecolor(PAPER)
        for family,label,color,marker in (("median","Median replacement",GRAY,"o"),
                                         ("resample","Column resampling","#705a8a","s"),
                                         ("spike","Five-SD spikes",TEAL,"^")):
            data=aggregate[(aggregate.model==model)&(aggregate.family==family)]
            ax.plot(100*data.rate,data["drop"],marker=marker,color=color,label=label,linewidth=2)
        ax.set_title(title,loc="left",fontweight="bold",color=INK)
        ax.set_xticks([10,30,50])
        ax.set_xlabel("Masked cells (%)")
        ax.grid(axis="y",alpha=.18)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Balanced accuracy lost (percentage points)")
    fig.suptitle("Measured damage as more cells are corrupted",fontweight="bold",size=17,color=INK)
    axes[0].legend(loc="upper center",bbox_to_anchor=(1.05,-.20),ncol=3,frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS/"measured-damage.png",dpi=155,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    overview()
    summary=ROOT/"replication"/"by_dataset.csv"
    if summary.exists():
        comparison(summary)

        damage_curves(ROOT/"replication"/"target_records.csv.gz")
