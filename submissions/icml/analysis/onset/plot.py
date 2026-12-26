"""Paper figures. The analytical curves use no simulated endpoints or fitted coefficients."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import PercentFormatter
from law import probability,crossing
from summary import root, series, median, fit_value

out=root.parents[1]/'figures'
ink,muted,blue,orange,teal,grid='#142b40','#53687b','#175ea1','#bc5b1a','#107f75','#dce4e9'
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavuserif','font.size':8,'text.color':ink,
'axes.labelcolor':ink,'axes.edgecolor':muted,'axes.linewidth':.6,'xtick.color':muted,'ytick.color':muted,
'xtick.labelsize':7.6,'ytick.labelsize':7.6,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
'axes.titlesize':9,'axes.labelsize':8.5,'axes.titleweight':'bold','xtick.major.size':2.5,'ytick.major.size':2.5})

def frame(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.6,c=grid)
    ax.set(ylim=(-.019,1.04),yticks=[0,.25,.50,.75,1],ylabel='Probability of consensus')
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.tick_params(pad=2)

def vectors(fig):
    for j,(file,label,col) in enumerate([('unbiased','Polarization',ink),('calibrated','Consensus',blue)]):
        with np.load(root/(file+'.npz')) as data:
            left=.636+j*.18
            fig.text(left+.076,.931,label,ha='center',fontsize=8.6,weight='bold',color=col)
            fig.text(left+.076,.862,[r'$a=0$',r'$a=0.79$'][j],ha='center',fontsize=8.1,color=muted)
            # The coordinate axes in each panel are the top two right-singular vectors.
            for i,key in enumerate(['w','eta']):
                x=data[key]
                x=x/np.linalg.norm(x,axis=1,keepdims=True)
                u,s,v=np.linalg.svd(x,full_matrices=False)
                z=x@v[:2].T
                if z[:,0].sum()<0: z[:,0]*=-1
                print(label,key,'variance retained',sum(s[:2]**2)/sum(s**2))
                ax=fig.add_axes([left,.456-.40*i,.152,.38],frameon=False)
                ax.set(xticks=[],yticks=[],xlim=(-1.065,1.065),ylim=(-1.065,1.065))
                ax.set_aspect('equal')
                if j==0: ax.set_ylabel(['Opinion','Trust'][i],labelpad=3,fontsize=8.5)
                ax.add_patch(plt.Circle((0,0),1,fc='#f8fafc',ec='#abc0ca',lw=.65,ls=(0,(2,2))))
                ax.add_collection(LineCollection(np.stack([np.zeros_like(z),z],axis=1),linewidths=.55,colors=col,alpha=.58))
                ax.scatter(*z.T,s=3,color=col,linewidths=0,zorder=4)
                ax.scatter([0],[0],s=5,c=ink,linewidths=0,zorder=5)
def wilson_errors(m,n):
    # Wilson 95% pointwise intervals for binomial counts.
    z=1.959963984540054
    mid=(m+z*z/(2*n))/(1+z*z/n)
    e=z*np.sqrt((m*(1-m)+z*z/(4*n))/n)/(1+z*z/n)
    return np.maximum(0,np.array([m-mid+e,mid+e-m]))


def transfer():
    # Shared-trust trials and extra runs with a distinct assessment per issue.
    a,values=series(5)
    emp=values.mean(axis=1)
    points={}
    for archive in ('agendas','separate'):
        runs=np.genfromtxt(root/(archive+'.csv'),delimiter=',',names=True)
        runs=runs[runs['time']==500]
        for shift in np.unique(runs['a']):
            observed=runs[runs['a']==shift]
            assert len(observed)==len(np.unique(observed['seed']))==40
            points[shift]=observed['consensus'].mean()
    x=np.array(sorted(points))
    y=np.array([points[j] for j in x])
    print('Shared and separate trust, predicted midpoints:',crossing(.5,5),crossing(.5**.2,1))
    print('Full model midpoints:',median(a,emp),median(x,y))
    fig,ax=plt.subplots(figsize=(5.65,2.43))
    fig.subplots_adjust(left=.113,bottom=.205,top=.957,right=.98)
    frame(ax)
    ax.set(xlim=(-.02,1.395),xticks=np.arange(0,1.31,.2),xlabel=r'Individual agreeableness $a$')
    z=np.linspace(0,1.395,701)
    ax.plot(z,probability(z,5),lw=1.8,c=blue)
    ax.plot(z,probability(z,1)**5,lw=1.7,c=orange,ls='--')
    for xx,yy,col,marker in [(a,emp,blue,'o'),(x,y,orange,'s')]:
        ax.errorbar(xx,yy,wilson_errors(yy,40),fmt=marker,c=col,mec='white',mew=.6,ms=4.4,
                    ecolor=col,elinewidth=.8,capsize=1.7,clip_on=False)
    ax.text(.455,.72,'Shared trust',color=blue,weight='bold',fontsize=8.5)
    ax.text(.455,.25,'Separate trust',color=orange,weight='bold',fontsize=8.5)
    ax.axvline(fit_value(),ls=(0,(2.8,2)),color=muted,lw=.8,zorder=1)
    ax.text(fit_value()-.025,.5,r'$\hat a = 0.79$',ha='right',va='center',color=muted,fontsize=8.5)
    fig.savefig(out/'transfer.pdf',metadata={'CreationDate':None})
    fig.savefig(out/'transfer.png',dpi=200)
    plt.close(fig)


def main():
    ah=fit_value()
    fig=plt.figure(figsize=(6.75,2.72))
    ax=fig.add_axes([.092,.185,.448,.69])
    ax.set_title('Analytical prediction',loc='left',pad=7)
    frame(ax)
    x=np.linspace(0,1.25,800)
    for p,c,ls,l in [(1,orange,'--','1 issue'),(5,blue,'-','5 issues'),(10,teal,':','10 issues')]:
        ax.plot(x,probability(x,p),color=c,ls=ls,lw=1.9 if p==5 else 1.5,label=l)
    ax.set(xlim=(0,1.2),xticks=np.arange(0,1.21,.2),xlabel=r'Individual agreeableness $a$')
    ax.set_xticklabels(['0','0.2','0.4','0.6','0.8','1.0','1.2'])
    ax.axvline(ah,ls=(0,(2.8,2)),color=muted,lw=.8,zorder=1)
    ax.plot([ah],[probability(ah)],'o',ms=5.7,color=blue,mec='white',mew=.85,clip_on=False)
    ax.annotate('LLM fit'+ '\n'+ r'$\hat a=0.79$',xy=(ah,.435),xytext=(.87,.435),va='center',ha='left',fontsize=7.6,
                arrowprops=dict(arrowstyle='-',color=muted,lw=.7),color=ink)
    ax.legend(loc='lower right',frameon=False,fontsize=7.25,handlelength=1.65,handletextpad=.4,borderaxespad=.25)
    vectors(fig)
    fig.savefig(out/'analytical.pdf',metadata={'CreationDate':None})
    fig.savefig(out/'analytical.png',dpi=200)
    plt.close(fig)

    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.75,2.59))
    fig.subplots_adjust(left=.089,bottom=.201,top=.852,right=.988,wspace=.32)
    ax.set_title('(a)  Consensus on five issues',loc='left',pad=7)
    frame(ax)
    x=np.linspace(0,.6,501)
    ax.plot(x,probability(x,5),lw=1.7,c=blue,label='Reduced model')
    a,y=series(5)
    sel=a<=.6
    m=y.mean(axis=1)
    ax.errorbar(a[sel],m[sel],wilson_errors(m[sel],y.shape[1]),fmt='o',c=ink,mec='white',
                mew=.6,ms=4.5,ecolor=muted,elinewidth=.78,capsize=1.7,label='Full model',clip_on=False)
    ax.set(xlim=(-.01,.607),xticks=np.arange(0,.61,.1),xlabel=r'Agreeableness $a$')
    ax.legend(frameon=False,fontsize=7.4,loc='lower right',borderaxespad=.4)
    bx.set_title('(b)  Effect of the number of issues',loc='left',pad=7)
    bx.grid(axis='y',lw=.6,c=grid)
    bx.set_axisbelow(True)
    bx.set(xlim=(.64,10.38),ylim=(.1,.96),xticks=[1,2,3,4,5,6,7,8,9,10],yticks=np.arange(.2,.91,.2),
           xlabel=r'Number of issues $P$',ylabel=r'Crossover $a_{50}$')
    ps=np.linspace(1,10,800)
    bx.plot(ps,crossing(.5,1)/np.sqrt(ps),color=blue,lw=1.6)
    bx.text(4.72,.672,r'$a_{50} = 0.790/\sqrt{P}$',fontsize=9.5,color=blue)
    from numpy.random import default_rng
    rng=default_rng(20261221)
    for p in (1,2,3,4,5,8,10):
        x,y=series(p)
        m=median(x,y.mean(axis=1))
        n=y.shape[1]
        draws=y[:,rng.integers(n,size=(2000,n))].mean(axis=2).T
        assert all(v[0]<.5<=v.max() for v in draws)
        bounds=np.quantile([median(x,v) for v in draws],[.025,.975])
        bx.errorbar([p],[m],np.abs(bounds[:,None]-m),fmt='o',ms=4.9,color=ink,mec='white',mew=.55,
                    elinewidth=.78,capsize=1.7,ecolor=muted)
    fig.savefig(out/'crossover.pdf',metadata={'CreationDate':None})
    plt.close(fig)
    transfer()

if __name__=='__main__': main()
