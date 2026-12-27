"""Two measures of a stranger's influence on Luna, before and after calibration."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from panel import HERE

plt.rcParams.update({"text.color":"#152d45","axes.labelcolor":"#314860",
                     "xtick.color":"#425b70","ytick.color":"#425b70","font.size":9.5,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.bottom":False,"axes.spines.left":False,
                     "xtick.major.size":0,"ytick.major.size":0,
                     "svg.fonttype":"none","svg.hashsalt":"luna-calibration"})
fig, axes = plt.subplots(1,2,figsize=(10.7,4.18))
fig.subplots_adjust(left=.065,right=.975,top=.78,bottom=.2,wspace=.21)
blue, orange = "#005c9e", "#be4f08"
levels = ["5","15","25","35","45","50","55","65","75","85","95"]
for ax,key,title,ytitle,lim in zip(axes,("post_trust","mean_delta"),
        ("Reported trust after the message","Influence on the listener’s opinion"),
        ("Mean rating out of 100","Half the difference between views, in points"),
        ((0,100),(-2,6))):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#d8e3e9",lw=.65)
    ax.axvspan(1.57,3.43,color="#edf4f7",zorder=0)
    ax.text(0,1.15,title,transform=ax.transAxes,weight="bold",fontsize=12)
    ax.text(0,1.05,ytitle,transform=ax.transAxes,color="#425b70",fontsize=9)
    if key=="mean_delta":
        ax.axhline(0,lw=1.05,color="#648293",zorder=1)
    for j,file in enumerate(("estimates.csv","heldout-estimates.csv")):
        with (HERE/file).open() as f:
            data={r["cue"]:float(r[key]) for r in csv.DictReader(f)}
        ticks = [-1.55]+list(range(11))
        vals = [data.get(c,np.nan) for c in ["none"]+levels]
        if not j:
            ax.plot(ticks[1:],vals[1:],color=blue,alpha=.67,lw=1.2)
        ax.scatter(ticks,vals,c=[blue,orange][j],s=[46,54][j],marker=["o","D"][j],
                   zorder=3+j,edgecolor="white",linewidth=.85,
                   label=["Calibration · 15 pairs per condition","New starting views · 10 pairs per condition"][j])
    ax.set_xticks(ticks,["None"]+levels,fontsize=8.6)
    ax.set(xlim=(-2.35,10.55),ylim=lim,xlabel="Correct answers in 100 earlier questions")
    ax.xaxis.labelpad=8
    ax.axvline(-.76,color="#c5d4da",lw=.7)
fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,ncol=2,loc="lower center",
           bbox_to_anchor=(.5,-.005),fontsize=9)
fig.savefig(HERE/"influence.svg",metadata={"Date":None})
