"""Draw aggregate agreement and gross switching at every synchronous round."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent


def draw():
    with (HERE/"trajectory.csv").open() as f:
        data=list(csv.DictReader(f))
    ink="#152c43"
    grey="#53677a"
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
        "axes.labelcolor":ink,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.spines.bottom":False,"axes.axisbelow":True,
        "xtick.major.size":0,"ytick.major.size":0,"xtick.color":grey,"ytick.color":grey,
        "pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.45))
    fig.subplots_adjust(left=.065,right=.972,top=.70,bottom=.173,wspace=.19)
    fig.text(.015,.917,"Eight Luna agents kept their original votes through 175 rounds",weight="bold",fontsize=15.4)
    fig.text(.015,.843,"One society, five issues and 1,400 exchanges. Both model forecasts use the same starting opinions, records and schedule.",color=grey,fontsize=10.3)
    x=[int(row["round"]) for row in data]
    for ax,title in zip(axes,("Mean majority across issues","Cumulative switches of side")):
        ax.set_title(title,loc="left",fontsize=11.5,weight="bold",pad=11)
        ax.set(xticks=range(0,176,35),xlim=(0,175))
        ax.set_xlabel("Round",labelpad=7)
        ax.grid(axis="y",lw=.7,color="#d3dfe6")
        ax.tick_params(pad=6)
        ax.axvline(105,color="#8b9da8",ls=(0,(3,3)),lw=1)
        for name,label,color in [("reference","Model, a = 0.792","#b75512"),
                                 ("zero","Model, a = 0","#07847c"),("luna","Luna","#223f83")]:
            y=([float(r[name]) for r in data] if ax is axes[0] else
               np.cumsum([int(r[name+"_switches"]) for r in data]))
            ax.step(x,y,where="post",lw=2.4 if name=="luna" else 1.9,
                    label=label,color=color,solid_capstyle="round")
    axes[0].set(ylim=(.475,1.035),yticks=[.5,.6,.7,.8,.9,1.])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    axes[1].set(ylim=(-1.6,36),yticks=[0,8,16,24,32])
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc="lower left",bbox_to_anchor=(.008,-.005),
               ncol=3,frameon=False,columnspacing=1.7,fontsize=9.6)
    fig.text(.968,.039,"Dashed lines mark the original round 105 checkpoint.",ha="right",color=grey,fontsize=9.2)
    fig.savefig(HERE/"luna.png",dpi=170)
    fig.savefig(HERE/"luna.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    draw()
