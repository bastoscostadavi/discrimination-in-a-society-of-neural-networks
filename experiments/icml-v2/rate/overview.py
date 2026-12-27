"""Main figure. Reference trajectories and forecasts from individual ratings only."""
from plot import HERE, plt, np, csv, PercentFormatter, INK, RED, BLUE, GOLD, read, save, LinearSegmentedColormap

with (HERE/'phase/phase.csv').open() as f:
    grid=[r for r in csv.DictReader(f) if int(r['exchanges_per_directed_pair'])==500
          and 0<=float(r['shared_shift_a'])<=.5 and float(r['mean_initial_trust'])<=.5]
with (HERE/'phase/replicate.csv').open() as f:
    replicate=[r for r in csv.DictReader(f) if int(r['time'])==500]
x=np.arange(11)*.05
z=np.array([float(r["consensus_fraction"]) for r in grid]).reshape(11,11).T
cmap=LinearSegmentedColormap.from_list("consensus",["#f4f1e9","#81c4c1","#0a535f"])
fig,axes=plt.subplots(1,3,figsize=(11.6,3.5),width_ratios=[1.04,1,1])
fig.subplots_adjust(left=.055,bottom=.29,top=.89,right=.98,wspace=.35)
ax=axes[0]
im=ax.pcolormesh(x,x,z,cmap=cmap,vmin=0,vmax=1,shading="nearest",rasterized=True)
ax.contour(x,x,z,levels=[.5],colors=[INK],linewidths=1.3)
ax.set(xticks=x[::2],yticks=x[::2],xlabel="Mean initial trust  $m$",ylabel="Shared shift  $a$",
       xlim=(-.025,.525),ylim=(-.025,.525))
ax.set_title("(a)   Bayesian model",loc="left",weight="bold",fontsize=12,pad=9)
for m in (0,.2):
    for a in (0,.2):
        values=[int(r['consensus']) for r in replicate if float(r['a'])==a and float(r['mean_trust'])==m]
        assert len(values)==100
        ax.scatter(m,a,marker='o',s=45,fc=RED,ec="white",lw=1.1,zorder=4)
        ax.annotate(f"{sum(values)}%",(m,a),xytext=(6,-10 if m==0 and a>0 else 4),textcoords="offset points",
                    weight="bold",color="white" if a+m>.3 else INK,fontsize=10)
bar=fig.colorbar(im,cax=fig.add_axes([.075,.092,.225,.033]),orientation="horizontal",ticks=[0,.5,1])
bar.ax.tick_params(length=2,labelsize=9)
bar.ax.xaxis.set_major_formatter(PercentFormatter(1,0))
for index,(name,nt) in enumerate([("haiku",195),("luna",390)],1):
    ax=axes[index]
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e1e7ea",lw=.8)
    for rule,title,color,style,lw in [
            ("observed","Observed",INK,"-",2.3),("trust","Initial trust only",GOLD,":",2.8),
            ("shift","Shift only",BLUE,"--",1.8),("both","Both factors",RED,"-",1.7)]:
        y=[float(r["mean_majority"]) for r in read("curves",name,rule)]
        assert len(y)==nt
        summary,=[r for r in read("rollouts",name,rule) if r["layout"]=="pooled"]
        np.testing.assert_allclose([y[38],y[-1]], [float(summary[k]) for k in ("mean39","last")])
        ax.plot(np.arange(1,nt+1),y,style,color=color,lw=lw,label=title)
    ax.set(xlim=(0,nt),ylim=(.5,1.025),xticks=np.linspace(0,nt,6),xlabel="Round",
           yticks=[.5,.6,.7,.8,.9,1],ylabel="Mean majority" if index==1 else "")
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_title(f"({chr(97+index)})   {name.title()}",weight="bold",fontsize=12,loc="left",pad=9)
fig.legend(*axes[1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.68,.01),
           frameon=False,ncol=4,columnspacing=1.2,handlelength=2.2,fontsize=10.5)
save(fig,"overview")
