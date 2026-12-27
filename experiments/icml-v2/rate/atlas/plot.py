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
navy, orange = '#172f42', '#fa843e'
cmap = LinearSegmentedColormap.from_list(
    'overlap', ['#f5f2e9','#cce8da','#80caba','#30aaa7','#077584','#004c65','#002e49'],N=512)
# Full-space pairwise cosine can be slightly negative in a finite population.
# Both figures use the same scale covering all 651 observed cell averages.
norm = mpl.colors.Normalize(-1/39, .625)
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
    """Directions on the unit circle in the leading uncentered SVD plane."""
    u = matrix / np.linalg.norm(matrix,axis=1)[:,None]
    xy = u @ np.linalg.svd(u,full_matrices=False)[2][:2].T
    # Orient the first axis toward the majority. Fix the arbitrary second sign.
    if xy[:,0].sum()<0:
        xy[:,0] *= -1
    if xy[np.abs(xy[:,1]).argmax(),1]<0:
        xy[:,1] *= -1
    return xy / np.linalg.norm(xy,axis=1)[:,None]


def portrait(ax, mat):
    ax.set(aspect='equal', xlim=(-1.045,1.045),ylim=(-1.045,1.045))
    ax.axis('off')
    ax.add_patch(Circle((0,0),1,ec='#acb9be',lw=1.0,ls=(0,(1.9,2.1)),fc='#f9fbfc'))
    xy = project(mat)
    ax.plot(np.stack([np.zeros(len(xy)),xy[:,0]]),
            np.stack([np.zeros(len(xy)),xy[:,1]]),c=navy,alpha=.49,lw=.77)
    ax.scatter(*xy.T,s=7,c=navy,lw=0,zorder=3)
    ax.scatter(0,0,s=15,c=navy,lw=0,zorder=4)


def phase():
    """Plot the measured grid with distrust increasing left to right."""
    from scipy.interpolate import RegularGridInterpolator
    fig = plt.figure(figsize=(11.2,5.4))
    serif = dict(fontfamily='DejaVu Serif',math_fontfamily='dejavuserif')
    ax = fig.add_axes([.068,.136,.402,.696])
    d = table('map')
    end = d[d['t']==500]
    a = np.unique(end['a'])
    distrust = np.unique(-end['m'])
    grid = np.full((len(a),len(distrust)), np.nan)
    grid[np.searchsorted(a,end['a']),np.searchsorted(distrust,-end['m'])] = end['mean_cosine']
    assert np.isfinite(grid).all() and grid.min()>=norm.vmin and grid.max()<=norm.vmax
    # Interpolate the scalar, then apply the colormap. Never extrapolate.
    interp = RegularGridInterpolator((a,distrust),grid,method='linear')
    x = np.linspace(distrust[0],distrust[-1],1501)
    y = np.linspace(a[0],a[-1],1251)
    img = ax.imshow(interp((y[:,None], x[None,:])),
                    extent=(x[0],x[-1],y[0],y[-1]), origin='lower',aspect='auto',
                    cmap=cmap,norm=norm,interpolation='none')
    for edge in ax.spines.values():
        edge.set(visible=True,edgecolor=ink)
    ax.set(yticks=np.arange(0,1.01,.2),xticks=np.arange(-2.,1.,.5))
    ax.set_xlabel(r'Initial distrust  $\bar{\mu}_0=-m$',**serif,fontsize=15,labelpad=4)
    ax.set_ylabel(r'Agreeableness  $a$',**serif,fontsize=15,labelpad=4)
    ax.tick_params(labelsize=12.5,length=4,width=.9)
    cb = fig.colorbar(img,cax=fig.add_axes([.085,.923,.368,.026]),orientation='horizontal',
                      ticks=[0,.15,.30,.45,.60])
    cb.ax.set_xticklabels(['0','0.15','0.30','0.45','0.60'])
    cb.ax.tick_params(labelsize=11.5,pad=2,length=3)
    cb.ax.set_title(r'Mean opinion overlap  $C_w$',weight='normal',fontsize=13.7,pad=6,**serif)
    cb.outline.set_edgecolor(ink)
    for label,(shift,trust) in EXAMPLES.items():
        ax.text(-trust,shift,label,va='center',ha='center',color=navy if label=='I' else 'white',
                fontsize=22,**serif)
    examples=table('examples')
    for name,mark in [('haiku','D'),('luna','o')]:
        row=examples[examples['setting']==name][0]
        pos=(-row['m'],row['a'])
        ax.scatter(*pos,marker=mark,s=75,c=orange,edgecolor=navy,lw=.8,zorder=3)
        ax.annotate(name.title(),pos,(10,0),textcoords='offset points',
                    ha='left',va='center',weight='bold',fontsize=14.5,color='white',**serif)
    p=np.load(HERE/'portraits.npz')
    size=.418
    width=size*fig.get_figheight()/fig.get_figwidth()
    for row,(kind,y) in enumerate([('opinion',.676),('trust',.224)]):
        fig.text(.523,y,kind.title(),ha='center',va='center',fontsize=15,rotation=90,color=navy)
        for col,(key,title) in enumerate([('I','Polarization'),('II','Consensus')]):
            x=.664+col*.238
            if row==0:
                fig.text(x,.938,key+'. '+title,ha='center',va='center',fontsize=15,
                         weight='bold',color=navy)
            portrait(fig.add_axes([x-width/2,y-size/2,width,size]),p[key+'_'+kind])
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
    ax.scatter(d['M'],d['B'],c=d['mean_cosine'],s=15,cmap=cmap,norm=norm,lw=.25,edgecolors='#a4babb')
    ax.set_title('Collective order',fontsize=14,pad=7)
    data=table('dynamics')
    for name,x,y in [('haiku',.88,.37),('luna',.59,.123)]:
        sub=data[(data['rule']=='observed')&(data['model']==name)]
        end=sub[sub['round']==sub['round'].max()]
        point=(end['M'].mean(),end['B'].mean())
        ax.scatter(*point,marker='o' if name=='luna' else 'D',color=orange,edgecolors=navy,lw=.9,s=67,zorder=3)
        ax.annotate(name.title(),point,(x,y),ha='center',va='center',weight='bold',
                    arrowprops=dict(arrowstyle='-',shrinkB=7,color=ink))
    for s,text,y in [(votes,'Two camps',.93),(shuffle(votes),'Shuffled',.19)]:
        point=order(s)[:2]
        ax.scatter(*point,marker='s',s=50,ec=ink,fc='white',lw=1.5,zorder=3)
        ax.annotate(text,point,(.242,y),va='center',weight='bold',
                    arrowprops=dict(arrowstyle='-',shrinkB=6,color=ink))
    save(fig,'vote_structure')


def forecast():
    '''Show the joint fit, from individual replies through strict vote changes to M.'''
    updates, switches, data = (table(name) for name in ('updates','switching','dynamics'))
    fig,axes = plt.subplots(2,3,figsize=(12.5,5.6),
                           gridspec_kw={'width_ratios':[1.08,.62,1.42]})
    fig.subplots_adjust(left=.1,right=.987,bottom=.135,top=.812,wspace=.365,hspace=.35)
    observed, model = navy, '#00887e'
    for i,name in enumerate(['haiku','luna']):
        left, middle, right = axes[i]
        u = updates[(updates['model']==name)&(updates['visit']=='first')]
        for ax in axes[i]:
            ax.grid(axis='y',color='#dae3e6',lw=.65)
            ax.set_axisbelow(True)
            ax.tick_params(length=3,pad=3)
        left.axvspan(40,50,facecolor='#e0e7e9',lw=0,zorder=0)
        left.set(xlim=(0,100),xticks=[0,20,40,60,80,100],ylabel='Change (points)',
                 ylim=(-1,30) if not i else (-.16,5),yticks=[0,10,20,30] if not i else range(6))
        left.plot(u['support'],u['both'],c=model,lw=2.5,ls='--')
        left.scatter(u['support'],u['observed'],s=48,color=observed,zorder=5,
                     edgecolors='white',lw=.8)
        left.text(-.31,.5,name.title(),rotation=90,ha='center',va='center',fontsize=16,
                  transform=left.transAxes,weight='bold',color=navy)

        # Pool trials in the highlighted bin. Preserve the real count of messages
        # on each schedule and integrate over unobserved trust for each trial.
        s = switches[(switches['model']==name)&(switches['lower']==40)]
        rates = np.array([s['switched'].sum(),s['expected'].sum()])/s['n'].sum()
        middle.set(xlim=(-.64,1.64),ylim=(0,1.1),xticks=[],yticks=[0,.5,1],
                   yticklabels=['0%','50%','100%'])
        middle.bar([0,1],rates,color=[observed,model],width=.69)
        for j,rate in enumerate(rates):
            middle.text(j,rate+.022,f'{rate:.1%}',ha='center',va='bottom',
                        fontsize=12.4,color=(observed,model)[j],weight='bold')

        d = data[(data['model']==name)&(data['seed']>=3)]
        finish = d['round'].max()
        times = np.arange(finish+1)
        right.set(xlim=(0,finish),ylim=(-.025,1.065),ylabel='Vote alignment  $M$',
                  yticks=[0,.25,.50,.75,1],
                  xticks=[0,39,100,150,195] if i==0 else [0,100,200,300,390])
        for j,(rule,color) in enumerate([('observed',observed),('both',model)]):
            paths = np.stack([d['M'][(d['rule']==rule)&(d['seed']==seed)]
                              for seed in (3,4)])
            avg = paths.mean(0)
            right.fill_between(times,paths.min(0),paths.max(0),color=color,lw=0,alpha=.11)
            right.plot(times,avg,c=color,lw=2.4,ls='--' if j else '-',zorder=3)
            t = finish if i else 39
            right.scatter(t,avg[t],s=36,fc=color,ec='white',lw=.7,clip_on=False,zorder=5)
            offset = [(-6,8),(-6,-21)][j] if i else [(-6,1),(6,-13)][j]
            right.annotate(f'{avg[t]:.2f}',(t,avg[t]),offset,textcoords='offset points',
                           ha='right' if i or j==0 else 'left',color=color,weight='bold',fontsize=12)
    for ax,title in zip(axes[0],['Individual response','Switching sides','Collective forecast']):
        ax.set_title(title,pad=9,color=navy,fontsize=15)
    axes[1,0].set_xlabel('Prior support for speaker’s side')
    axes[1,1].set_xlabel('Prior support 40–49',labelpad=22)
    axes[1,2].set_xlabel('Round')
    fig.legend([Line2D([],[],color=observed,lw=2.4,marker='o'),
                Line2D([],[],color=model,lw=2.4,ls='--')],
               ['Observed LLM','Bayesian prediction'],loc='upper center',
               bbox_to_anchor=(.54,1.015),ncol=2,frameon=False,fontsize=13)
    save(fig,'forecast_order')


if __name__=='__main__':
    plots={'phase_vectors':phase,'vote_structure':structure,'forecast_order':forecast}
    for name in (sys.argv[1:] or plots):
        plots[name]()
