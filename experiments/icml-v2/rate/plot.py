"""Plot the finite-schedule phase maps, population forecasts and profiled errors."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

HERE=Path(__file__).resolve().parent
INK="#172f43"
RED="#b93832"
BLUE="#007a87"
GOLD="#be730c"
plt.rcParams.update({"font.size":11, "text.color":INK,"axes.labelcolor":INK,
                     "xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#8a9aa4",
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})


def read(file,name,rule=None):
    with (HERE/(file+".csv")).open() as f:
        return [row for row in csv.DictReader(f) if row["model"]==name and
                (rule is None or row["rule"]==rule)]


def grid(file,name,field):
    rows=read(file,name)
    x,y=[np.unique([float(r[k]) for r in rows]) for k in ("mean_trust","a")]
    z=np.array([float(r[field]) for r in rows]).reshape(len(y),len(x))
    return x,y,z


def save(fig,name):
    fig.savefig(HERE/(name+".png"),dpi=160,bbox_inches="tight",pad_inches=.08)
    fig.savefig(HERE/(name+".pdf"),bbox_inches="tight",pad_inches=.08,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main():
    cmap=LinearSegmentedColormap.from_list("consensus",["#f4f1e9","#81c4c1","#0a535f"])
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.15))
    fig.subplots_adjust(left=.075,right=.99,bottom=.16,top=.94,hspace=.51,wspace=.27)
    for i,(name,nt) in enumerate([("haiku",195),("luna",390)]):
        label=name.title()
        row=read("fit",name,"both")[0]
        a,m,r=[float(row[k]) for k in ("a","mean_trust","rate")]
        x,y,z=grid("matched",name,"consensus")
        ax=axes[0,i]
        im=ax.pcolormesh(x,y,z,cmap=cmap,vmin=0,vmax=1,shading="nearest",rasterized=True)
        ax.contour(x,y,z,levels=[.5],colors=[INK],linewidths=.9)
        ax.scatter(m,a,s=95,c=RED,ec="white",lw=1.6,zorder=4)
        ax.set(xlabel="Mean initial trust  $m$",ylabel="Shared shift  $a$",
               yticks=[0,.5,1.,1.5],xticks=np.arange(0,3.51,.5))
        ax.set_title(f"({chr(97+i)})  {label} schedule, {nt} rounds,  "+r"$\lambda$"+f" = {r:.2f}",
                     weight="bold",fontsize=12,loc="left",pad=9)
        ax=axes[1,i]
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e7ea",lw=.8)
        for file,rule,title,color,style,lw in [
                ("curves","observed","Observed",INK,"-",2.35),
                ("curves","both","Fit to ratings",RED,"-",1.9),
                ("aggregate_curves","both","Fit to majorities",BLUE,"--",1.9),
                ("aggregate_curves","trust","Fit to majorities, $a=0$",GOLD,":",2.3)]:
            y=np.array([float(d["mean_majority"]) for d in read(file,name,rule)])
            assert len(y)==nt
            ax.plot(np.arange(1,nt+1),y,style,color=color,lw=lw,label=title)
        ax.set(xlim=(0,nt),ylim=(.5,1.025),xticks=np.linspace(0,nt,6),xlabel="Round",
               yticks=[.5,.6,.7,.8,.9,1],ylabel="Mean majority")
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_title(f"({chr(99+i)})  {label} in two held-out populations",weight="bold",
                     fontsize=12,loc="left",pad=8)
    fig.colorbar(im,ax=axes[0,:],ticks=[0,.5,1],label="Consensus frequency",pad=.025,aspect=13)
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc="lower center",
               bbox_to_anchor=(.52,.004),frameon=False,ncol=4,columnspacing=1.6)
    save(fig,"placement")

    fig,axes=plt.subplots(1,2,figsize=(10.8,3.55))
    fig.subplots_adjust(left=.075,right=.99,bottom=.26,top=.9,wspace=.23)
    for ax,name in zip(axes,("haiku","luna")):
        x,y,z=grid("profile",name,"mae_pp")
        im=ax.pcolormesh(x,y,z-z.min(),shading="nearest",cmap="cividis_r",vmin=0,vmax=10,rasterized=True)
        ax.contour(x,y,z-z.min(),levels=[.5],colors=["#91272d"],linewidths=1.4)
        for file,marker,color,label in [("fit","o",RED,"Fit to ratings"),
                                        ("aggregate","D",INK,"Fit to majorities")]:
            row=read(file,name,"both")[0]
            ax.scatter(float(row["mean_trust"]),float(row["a"]),s=78,marker=marker,c=color,
                       ec="white",lw=1.4,label=label,zorder=3)
        ax.set(xlabel="Mean initial trust  $m$",ylabel="Shared shift  $a$",xticks=[0,1,2,3,4])
        ax.set_title(name.title(),loc="left",weight="bold")
    fig.colorbar(im,ax=axes,label="Excess error (pp)",pad=.025,extend="max")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=2)
    save(fig,"profile")


if __name__=="__main__":
    main()
