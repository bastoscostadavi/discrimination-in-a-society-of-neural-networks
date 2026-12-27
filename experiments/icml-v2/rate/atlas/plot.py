"""Generate the three main figures from saved simulation and replay outputs."""
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from measure import HERE, EXAMPLES, order, np

ink, rust, green, muted = '#172431', '#b9502a', '#086d6b', '#6a737d'
cmap = LinearSegmentedColormap.from_list('trust',[rust,'#efa56f','#faf0ce','#81c7bb',green])
norm = mpl.colors.Normalize(0, 1, clip=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':13,
                     'text.color':ink, 'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.edgecolor':muted,'axes.linewidth':.8,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'mathtext.fontset':'dejavusans','axes.titleweight':'bold'})


def table(name):
    return np.genfromtxt(HERE/(name+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')


def save(fig, name):
    fig.savefig(HERE/(name+'.pdf'),bbox_inches='tight',pad_inches=.04,
                metadata={'CreationDate':None, 'ModDate':None})
    plt.close(fig)


def project(matrix):
    # Preserve lengths after projection. Orient each plane deterministically.
    u = matrix / np.linalg.norm(matrix,axis=1)[:,None]
    basis = np.linalg.svd(u,full_matrices=False)[2][:2].T
    xy = u @ basis
    xy *= np.sign(xy[np.abs(xy).argmax(0),np.arange(2)])
    if xy[:,0].sum()<0:
        xy[:,0] *= -1
    d = np.deg2rad(28)
    return xy @ np.array([[np.cos(d),np.sin(d)],[-np.sin(d),np.cos(d)]])


def portrait(ax, mat):
    ax.set(aspect='equal',xlim=(-1.09,1.09),ylim=(-1.09,1.09))
    ax.axis('off')
    ax.add_patch(Circle((0,0),1,ec='#b3babe',lw=.9,fc='#f8faf9'))
    xy = project(mat)
    for x,y in xy:
        ax.annotate('',(x,y),(0,0),arrowprops=dict(arrowstyle='-|>',lw=1.03,
                    color=ink,alpha=.62,mutation_scale=9,shrinkA=0,shrinkB=0))
    ax.scatter(0,0,s=13,c=ink)


def phase():
    fig=plt.figure(figsize=(11,4.7))
    ax=fig.add_axes([.06,.15,.411,.818])
    d=table('map')
    end=d[d['t']==500]
    a,m=np.unique(end['a']),np.unique(end['m'])
    artist=ax.imshow(end['T_mu'].reshape(len(a),len(m)).T,extent=(a[0]-.025,a[-1]+.025,m[0]-.05,m[-1]+.05),
                     origin='lower',aspect='auto',cmap=cmap,norm=norm,interpolation='none')
    ax.set(xlabel='Agreeableness  $a$',ylabel='Initial trust  $m$',
           yticks=[-.8,-.4,0,.4,.8,1.2,1.6,2],xticks=np.arange(0,1.1,.2))
    cbar=fig.colorbar(artist,cax=fig.add_axes([.489,.15,.014,.818]),ticks=np.linspace(0,1,6))
    cbar.set_label('Mean signed trust  $T_\\mu$',labelpad=6)
    for label,(x,y) in EXAMPLES.items():
        ax.scatter(x,y,s=390,color='white',edgecolor=ink,lw=.8,zorder=4)
        ax.text(x,y,label,va='center',ha='center',fontsize=13,weight='bold',zorder=5)
    d=table('examples')
    for name,mark in [('haiku','D'),('luna','o')]:
        r=d[d['setting']==name][0]
        ax.scatter(r['a'],r['m'],marker=mark,s=88,c=ink,edgecolor='white',lw=1.6)
        ax.annotate(name.title(),(r['a'],r['m']),(-11,0),textcoords='offset points',
                    ha='right',va='center',weight='bold',fontsize=14,color='white')
    ax.scatter(0,0,c='white',s=88,marker='+',lw=1.7,clip_on=False)
    ax.annotate('Symmetric prior',(0,0),(.03,.74),color='white',weight='bold',
                arrowprops=dict(arrowstyle='-',color='white',lw=1.3,shrinkB=6))
    p=np.load(HERE/'portraits.npz')
    for row,(key,title) in enumerate([('I','Polarization'),('II','Consensus')]):
        y=.515-row*.50
        fig.text(.813,y+.438,key+'.  '+title,ha='center',va='center',fontsize=15,weight='bold')
        for col,kind in enumerate(['opinion','trust']):
            x=.713+col*.199
            portrait(fig.add_axes([x-.09,y+.041,.18,.358]),p[key+'_'+kind])
            fig.text(x,y+.014,('Opinions','Trust')[col],ha='center',va='center',fontsize=13)
    save(fig,'phase_vectors')


def shuffle(votes):
    return np.random.default_rng(42).permuted(votes,axis=0)


def structure():
    fig=plt.figure(figsize=(11,3.58))
    votes=np.load(HERE/'portraits.npz')['I_votes']
    idx=np.argsort(-votes[:,0],kind='stable')
    for i,(s,label) in enumerate([(votes,'Two camps'),(shuffle(votes),'Shuffled votes')]):
        y=.555-.43*i
        ax=fig.add_axes([.054,y,.485,.244])
        ax.pcolormesh(s[idx].T,cmap=ListedColormap(['#c9d4d9',ink]),edgecolors='white',lw=.5)
        ax.set(yticks=np.arange(5)+.5,yticklabels=range(1,6),xticks=[],ylabel='Issue')
        ax.invert_yaxis()
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(length=0)
        _,b,*_=order(s)
        ax.set_title(label,loc='left',fontsize=14,pad=6)
        ax.set_title(f'$M=0.0225$    $B={b:.3f}$',loc='right',weight='regular',fontsize=12,pad=6)
    ax.set_xlabel('Agent  (same order in both panels)')
    d=table('map')
    d=d[d['t']==500]
    ax=fig.add_axes([.641,.17,.345,.706])
    ax.set(xlim=(-.045,1.045),ylim=(-.045,1.05),xticks=np.arange(0,1.1,.25),
           yticks=np.arange(0,1.1,.25),xlabel='Vote alignment  $M$',ylabel='Camp structure  $B$')
    ax.scatter(d['M'],d['B'],c=d['T_mu'],s=15,cmap=cmap,norm=norm,lw=0,alpha=.8)
    ax.set_title('Collective order',fontsize=14,pad=7)
    data=table('dynamics')
    for name,x,y in [('haiku',.88,.37),('luna',.59,.123)]:
        sub=data[(data['rule']=='observed')&(data['model']==name)]
        end=sub[sub['round']==sub['round'].max()]
        point=(end['M'].mean(),end['B'].mean())
        ax.scatter(*point,marker='o' if name=='luna' else 'D',color=ink,edgecolors='white',s=67,zorder=3)
        ax.annotate(name.title(),point,(x,y),ha='center',va='center',weight='bold',
                    arrowprops=dict(arrowstyle='-',shrinkB=7,color=ink))
    for s,text,y in [(votes,'Two camps',.93),(shuffle(votes),'Shuffled',.19)]:
        point=order(s)[:2]
        ax.scatter(*point,marker='s',s=50,ec=ink,fc='white',lw=1.5,zorder=3)
        ax.annotate(text,point,(.242,y),va='center',weight='bold',
                    arrowprops=dict(arrowstyle='-',shrinkB=6,color=ink))
    save(fig,'vote_structure')


def forecast():
    fig,axes=plt.subplots(2,2,figsize=(10.45,5.1))
    fig.subplots_adjust(hspace=.42,wspace=.27,top=.86)
    updates=table('updates')
    data=table('dynamics')
    colors=[ink,green,rust]
    styles=['-','-','--']
    labels=['Observed','Fitted $a,m,\\lambda$','Refitted with $a=0$']
    for i,name in enumerate(['haiku','luna']):
        left,right=axes[i]
        u=updates[(updates['model']==name)&(updates['visit']=='first')]
        left.set(xlim=(0,100),ylim=(-1,30) if not i else (-.16,5),ylabel='Change (points)',
                 yticks=[0,10,20,30] if not i else [0,1,2,3,4,5])
        right.set(xlim=(0,5*(i+1)),ylim=(-.03,1.04),ylabel='Vote alignment  $M$',
                  yticks=[0,.25,.50,.75,1],xticks=range(0,5*(i+1)+1,1+i))
        for ax in (left,right):
            ax.grid(axis='y',color='#d9e1e2',lw=.65)
            ax.set_axisbelow(True)
        for j,rule in enumerate(['observed','both','trust']):
            d=data[(data['model']==name)&(data['rule']==rule)&(data['seed']>=3)]
            paths=d['M'].reshape(2,-1)
            options=dict(c=colors[j],ls=styles[j],lw=2,zorder=5-j)
            if j:
                left.plot(u['support'],u[rule],**options)
            else:
                left.scatter(u['support'],u[rule],s=40,color=ink,zorder=5,edgecolors='white',lw=.85)
            right.plot(np.arange(paths.shape[1])/39,paths.mean(0),**options)
        left.text(-.285,.5,name.title(),rotation=90,ha='center',va='center',fontsize=15,
                  transform=left.transAxes,weight='bold')
    axes[0,0].set_title('Individual response',pad=9)
    axes[0,1].set_title('Autonomous forecast',pad=9)
    axes[1,0].set_xlabel('Prior support for speaker’s side')
    axes[1,1].set_xlabel('Cycles of 39 rounds')
    fig.legend([Line2D([],[],color=c,ls=s,lw=2,marker=None if i else 'o')
                for i,(c,s) in enumerate(zip(colors,styles))],labels,
               loc='lower center',bbox_to_anchor=(.51,.95),ncol=3,frameon=False)
    save(fig,'forecast_order')


if __name__=='__main__':
    plots={'phase_vectors':phase,'vote_structure':structure,'forecast_order':forecast}
    for name in (sys.argv[1:] or plots):
        plots[name]()
