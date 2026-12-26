"""Render the two archived protocols on their own time axes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
INK, AX, GRID = "#12293f", "#53697f", "#dce4eb"
STYLES = [
    ("observed", "data", "Haiku", INK, "solid"),
    ("fitted", "both", r"Fitted prior, $a=0.792$", "#0075b2", "solid"),
    ("fitted", "zero", r"Fitted prior, $a=0$", "#c45704", (0, (4, 1.5))),
    ("symmetric","both", r"Symmetric prior, $a=0.792$", "#6b539c", (0, (1.1, 1.2))),
]


def main():
    plt.rcParams.update({
        "pdf.fonttype":42, "font.size":8.1, "font.family":"DejaVu Sans",
        "text.color":INK, "axes.labelcolor":INK, "axes.spines.top":False,
        "axes.spines.right":False, "axes.edgecolor":AX, "axes.linewidth":.6,
        "xtick.color":AX, "ytick.color":AX, "xtick.major.width":.5, "ytick.major.width":.5,
        "xtick.major.size":2.3, "ytick.major.size":2.3,
    })
    with (HERE/"curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(6.73,2.45),sharey=True)
    fig.subplots_adjust(left=.101,right=.98,top=.86,bottom=.308,wspace=.1)
    for P, ax, title in zip((1,5),axes,("(a)  One issue", "(b)  Five issues")):
        ax.set_title(title,loc="left",fontsize=9.3,fontweight="bold",pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,lw=.6)
        rounds = 39 if P == 1 else 195
        ax.set(xlim=(0,rounds),ylim=(.485,1.027),yticks=[.5,.6,.7,.8,.9,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        if P==1:
            ax.set(xticks=[0,5,10,15,20,25,30,35,39],ylabel="Mean majority share",
                   xlabel="Rounds")
        else:
            ax.set(xticks=[0,39,78,117,156,195],xlabel="Rounds")
            ax.axvline(39,color=AX,lw=.75,ls=(0,(2,2)),zorder=0)
            ax.text(42,.508,"End of first cycle",fontsize=7.1,color=AX,va="bottom")
        for i,(prior,shift,label,color,ls) in enumerate(STYLES):
            tr = [r for r in rows if (r["P"],r["prior"],r["shift"])==(str(P),prior,shift)]
            x,y = [int(r["round"]) for r in tr],[float(r["majority"]) for r in tr]
            assert x==list(range(rounds+1))
            ax.plot(x,y,label=label,color=color,lw=(2 if i==0 else 1.55),
                    ls=ls,zorder=i+2)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc="lower center",
               bbox_to_anchor=(.514,.003),fontsize=7.8,ncols=4,
               handlelength=2.,handletextpad=.37,columnspacing=1.2)
    fig.savefig(HERE/"matched.pdf", metadata={"CreationDate":None})
    fig.savefig(HERE/"matched.png",dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()
