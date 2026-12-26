"""Regenerate the response and horizon panels from the saved tables."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT / "calibration"))
import calibrate as c

BLUE, ORANGE, INK, GREY = "#135F9B", "#B74F0B", "#172F43", "#687884"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.1,"axes.labelsize":8.5,
                     "axes.titlesize":9.4,"text.color":INK,"axes.labelcolor":INK,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "xtick.color":INK,"ytick.color":INK,"axes.linewidth":.6,
                     "xtick.major.size":2.6,"ytick.major.size":2.6,
                     "axes.edgecolor":"#8293A2","pdf.fonttype":42})
def observations(fits):
    rows=[]
    for name,views,_,d in c.populations():
        if not name.startswith("large"):
            continue
        pred=[np.concatenate([after for _,_,_,_,after,_ in c.predict(fits[model],d,views,True)])
              for model in ("no_shift","a_b")]
        side,prior=d["side"].ravel(),d["before"].ravel()
        rows.append(np.column_stack([np.where(side>0,prior,100-prior),
                  *[(a-prior)*side for a in [d["after"].ravel()]+pred]]))
    return np.vstack(rows)

def main():
    fits=json.loads((c.HERE/"fits.json").read_text())
    obs=observations(fits)
    assert len(obs)==39000
    # Average predictions at the same prior opinions as observations in each interval.
    edges=np.arange(10,100,10)
    groups=np.digitize(obs[:,0],edges)
    means=np.array([obs[groups==i].mean(axis=0) for i in range(10)])
    fig, (ax,bx)=plt.subplots(1,2,figsize=(6.75,2.47))
    fig.subplots_adjust(left=.069,right=.978,bottom=.198,top=.85,wspace=.345)
    for pane in ax,bx:
        pane.set_axisbelow(True)
        pane.grid(axis="y",color="#d6dfe5",lw=.55)
        pane.tick_params(pad=2)
    ax.set_title("(a)   Responses in Haiku populations",loc="left",weight="bold",pad=7)
    for col,label,color,style,marker in [(3,"Fitted shifts",BLUE,"-",""),(2,"No shifts",ORANGE,"--",""),(1,"Haiku",INK,"","o")]:
        ax.plot(means[:,0],means[:,col],color=color,ls=style,lw=1.7,marker=marker,
                ms=4,markeredgewidth=.55,mec="white",label=label)
    handles,labels=ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in (2,0,1)],[labels[i] for i in (2,0,1)],
              loc="upper right",bbox_to_anchor=(1.05,1.035),frameon=False,fontsize=8,handlelength=1.8,handletextpad=.4)
    ax.set(xlim=(0,100),ylim=(-1,36),xticks=np.arange(0,101,20),yticks=(0,10,20,30),
           xlabel="Prior support for the speaker’s side",ylabel="Mean change (points)")
    bx.set_title(r"(b)   Opinion model at $b=0$",loc="left",weight="bold",pad=7)
    df=np.genfromtxt(ROOT/"slice"/"replicates.csv",delimiter=",",names=True)
    x=np.unique(df["a"])
    xhat=x[np.abs(x-fits["a_b"]["params"]["a_nolabels"]).argmin()]
    bx.axvline(xhat,lw=.9,ls=":",color=GREY)
    for duration,label,color,style in [(500,"500",INK,"-"),(10,"10",BLUE,"--"),(5,"5",ORANGE,"-.")]:
        data=df[df["exchanges_per_pair"]==duration]
        y=np.array([data["mean_majority"][data["a"]==a].mean() for a in x])
        bx.plot(x,y,color=color,ls=style,lw=1.55,marker="o",ms=3.5,mec="white",mew=.5,label=label)
    bx.set(xlim=(-.02,1.225),ylim=(.50,1.03),xticks=[0,.3,.6,.9,1.2],yticks=np.arange(.5,1.01,.1),
           xlabel=r"Agreeableness $a$",ylabel="Mean majority share")
    bx.yaxis.set_major_formatter(PercentFormatter(1,0))
    bx.legend(loc="lower left",bbox_to_anchor=(.183,-.001),ncol=3,frameon=False,
              fontsize=7.9,handlelength=1.8,columnspacing=.8,handletextpad=.3,borderaxespad=0.)
    bx.text(.74,.598,"Exchanges per ordered pair",fontsize=7.8,ha="center",
            bbox=dict(fc="white",ec="none",pad=.2))
    bx.annotate(r"Haiku $\hat a$",xy=(xhat,.668),xytext=(.56,.665),fontsize=8,color=GREY,
                ha="center",va="center",arrowprops={"color":GREY,"arrowstyle":"->","lw":.75})
    fig.savefig(ROOT.parent/"figures"/"validation.pdf",metadata={"CreationDate":None})
    for lower, upper in [(0,50),(50,101),(70,101)]:
        o=obs[(obs[:,0]>=lower)&(obs[:,0]<upper)]
        print(lower,upper,len(o),np.sqrt(np.mean((o[:,1,None]-o[:,2:])**2,axis=0)))
    print("N per bin",np.bincount(groups))
if __name__=="__main__":
    main()
