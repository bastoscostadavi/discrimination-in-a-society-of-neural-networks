"""Plot the measured cell frequencies and interpolated midpoints."""
from analyze import A, I, J, SD, LABELS, HERE, np, csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
from matplotlib.ticker import PercentFormatter

ink, soft, accent = "#102d44", "#435f72", "#d35214"
cmap = LinearSegmentedColormap.from_list("consensus",[
    "#f0f5f6","#c5e4df","#75c5bc","#2c969c","#175478","#0e2e51"])
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
    "axes.labelcolor":ink,"xtick.color":soft,"ytick.color":soft,
    "xtick.major.size":0,"ytick.major.size":0,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
    "pdf.fonttype":42})


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(HERE/(name+".png"),dpi=175)
    fig.savefig(HERE/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def phase():
    data, points = rows("grid.csv"),rows("boundary.csv")
    fig, axes = plt.subplots(1,2,figsize=(11.4,5.55),sharey=True)
    fig.subplots_adjust(left=.075,bottom=.245,top=.795,right=.985,wspace=.095)
    fig.text(.015,.941,"Consensus across initial distrust distributions",size=16,weight="bold")
    fig.text(.015,.885,"Color shows the share of 100 populations with at least 90% agreement on all five issues.",size=11,color=soft)
    for ax,t in zip(axes,(10,500)):
        names = LABELS[:len(SD)]
        values = np.array([[float(r["frequency"]) for r in data if
                            r["prior"]==name and int(r["time"])==t] for name in names])
        line = [r for r in points if r["prior"] in names and int(r["time"])==t and r["required_votes"]=="36"]
        assert [r["prior"] for r in line]==names
        mid = np.array([float(r["a50"] or 'nan') for r in line])
        # Use the true cell spacing, clipped to the display range.
        heat = ax.pcolormesh(SD,A,values.T,cmap=cmap,vmin=0,vmax=1,shading="nearest",
                             edgecolors="face",linewidth=.01)
        ax.set(xlim=(0,1),ylim=(0,1.2),xticks=np.arange(6)/5,yticks=np.arange(7)/5)
        ax.tick_params(pad=6)
        ax.set_title(f"After {t} exchanges per directed pair",loc="left",size=11,pad=10,weight="bold")
        for idx,tag in [(I,"Luna"),(J,"Paper")]:
            ax.axvline(SD[idx],ls=(0,(3,3)),color=soft,lw=1.0)
            ax.axvline(SD[idx],ls=(3,(3,3)),color="#fff",lw=1.0)
            ax.text(SD[idx]+.017,.06,tag,fontsize=9.7,color=ink,weight="bold")
        ax.plot(SD,mid,"o-",lw=2.1,color=accent,ms=3.4,
                path_effects=[pe.Stroke(linewidth=4,foreground="white"),pe.Normal()])
    axes[0].set_ylabel("Shared shift  a",labelpad=9)
    fig.text(.53,.144,"Initial standard deviation of raw distrust  σ",ha="center",size=11)
    cax=fig.add_axes([.083,.055,.315,.026])
    cb=fig.colorbar(heat,cax=cax,orientation="horizontal",format=PercentFormatter(1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9,pad=4)
    fig.add_artist(plt.Line2D([.46,.49],[.066,.066],transform=fig.transFigure,color=accent,lw=2.2))
    fig.text(.5,.066,"50% consensus threshold",va="center",fontsize=10)
    fig.text(.985,.066,"Luna σ = 0.059    Paper σ = 0.577",va="center",ha="right",color=soft,fontsize=9.3)
    save(fig,"phase")


def detail():
    data, points = rows("grid.csv"),rows("boundary.csv")
    fig,(ax, bx) = plt.subplots(1,2,figsize=(11.4,4.75))
    fig.subplots_adjust(left=.075,right=.977,bottom=.22,top=.78,wspace=.26)
    fig.text(.015,.932,"How far does the transition move?",size=16,weight="bold")
    fig.text(.015,.865,"Random issue directions, 500 exchanges per directed pair on average. Shading gives pointwise 95% intervals.",color=soft,size=10.5)
    for axis in [ax,bx]:
        axis.set_axisbelow(True)
        axis.grid(axis="y",lw=.7,color="#dae3e7")
        axis.tick_params(pad=6)
    for i,color,label in [(I,accent,"Luna spread"),(J,"#056785","Paper spread")]:
        curve=[x for x in data if int(x["time"])==500 and x["prior"]==LABELS[i] and .1<=float(x["a"])<=.55]
        a,p,l,h=np.array([[float(r[k]) for k in ("a","frequency","lo","hi")] for r in curve]).T
        ax.fill_between(a,l,h,color=color,alpha=.12,linewidth=0)
        ax.plot(a,p,"o-",color=color,ms=3.8,lw=1.9,label=label)
    ax.axhline(.5,linestyle="--",lw=.9,color=soft)
    ax.set(xlabel="Shared shift  a",ylabel="Populations at consensus",ylim=(-.02,1.02),xlim=(.1,.55))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left",frameon=False,fontsize=9)
    ax.set_title("Consensus frequency",loc="left",weight="bold",pad=9,size=11)
    selection = [r for r in points if r["time"]=="500" and r["required_votes"]=="36" and r["prior"].startswith("U")]
    x,mid,lo,hi=np.array([[float(r[k]) for k in ("sd","a50","lo","hi")] for r in selection]).T
    bx.fill_between(x,lo,hi,color="#056785",alpha=.14,linewidth=0)
    bx.plot(x,mid,"o-",color=ink,ms=4,lw=1.7)
    for i,color,tag in [(I,accent,"Luna"),(J,"#056785","Paper")]:
        bx.plot(x[i],mid[i],"o",color=color,ms=8,mec="white")
        bx.annotate(f"{tag}  {mid[i]:.3f}",(x[i],mid[i]),xytext=(0,33),textcoords="offset points",
                    color=color,fontsize=10,weight="bold",arrowprops=dict(arrowstyle="-",color=color))
    bx.set(ylim=(.20,.39),xlim=(-.02,1.02),xlabel="Initial standard deviation  σ",
           ylabel="Shared shift at 50% consensus",yticks=[.20,.24,.28,.32,.36])
    bx.set_title("Midpoint of the transition",loc="left",weight="bold",pad=9,size=11)
    fig.text(.015,.038,"Wilson intervals appear on the left and bootstrap intervals over whole populations on the right. Both use zero-mean uniform priors.",size=9.2,color=soft)
    save(fig,"transition")


if __name__=="__main__":
    phase()
    detail()
