"""Rebuild the phase figure from the two sweeps and the isolated-update fits."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
INK = '#15212f'
MODEL = ('T_mu', 'R_wmu', 'R_muc')
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'text.color': INK,
    'mathtext.fontset': 'dejavuserif', 'axes.linewidth': .65,
    'axes.labelsize': 9.5, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .65,
    'ytick.major.width': .65, 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
    'pdf.fonttype': 42, 'pdf.compression': 9,
})


def draw_grid(ax, source, title, xticks, yticks):
    with np.load(ROOT/source) as z:
        rgb = np.stack([z[k] for k in MODEL], axis=-1)
        a, b = z['a'], z['b']
    assert rgb.shape == (len(b), len(a), 3)
    # The data grid specifies pixel centers, including the boundary coordinates.
    da, db = np.diff(a)[0]/2, np.diff(b)[0]/2
    extent = [a[0]-da, a[-1]+da, b[0]-db, b[-1]+db]
    ax.imshow(.35 + .65*np.clip(rgb, 0, 1), extent=extent, origin='lower',
              aspect='auto', interpolation='nearest')
    ax.set(xlim=(a[0], a[-1]), ylim=(b[0], b[-1]), xticks=xticks, yticks=yticks,
           xlabel=r'Agreeableness $a$', ylabel=r'Group bias $b$')
    ax.set_title(title, loc='left', fontsize=10, fontweight='bold', pad=6)


COLORS = np.array(['#B03A34']*20 + ['#3B6FA8']*20)
KAPPA = np.r_[np.ones(20), -np.ones(20)]
ORDER = np.array([i for pair in zip(range(20), range(20,40)) for i in pair])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def reduction(v, trust=False):
    u = unit(np.asarray(v, dtype=float))
    _, sv, vt = np.linalg.svd(u, full_matrices=False)
    axes = vt[:2].T
    c = u @ axes
    refs = np.stack([unit(KAPPA), unit(np.ones(40))]) @ axes if trust else None
    free = [0,1]
    if trust and np.linalg.norm(refs[0]) > 1e-9:
        basis = np.linalg.qr(np.column_stack([refs[0], np.eye(2)]))[0][:,:2]
        basis *= np.sign(basis[:,0] @ refs[0]) or 1.
        c, refs = c @ basis, refs @ basis
        free = [1]
    else:
        flip = np.sign(c[KAPPA==1,0].mean()) or 1.
        c[:,0] *= flip
        if refs is not None:
            refs[:,0] *= flip
        free = [1]
    for j in free:
        flip = np.sign(c[np.argmax(abs(c[:,j])),j]) or 1.
        c[:,j] *= flip
        if refs is not None:
            refs[:,j] *= flip
    captured = float((sv[:2]**2).sum()/(sv**2).sum())
    return c, captured, refs


def load_state(a,b):
    ia, ib = int(round((a+1)*100)), int(round((b+1)*100))
    i = ib*201+ia
    with np.load(ROOT/'data-201'/f'point-{i:05d}.npz') as z:
        w, eta = z['w'].astype(float), z['eta'].astype(float)
        off = ~np.eye(40,dtype=bool)
        np.testing.assert_allclose(eta[off].mean(),float(z['T_mu']),atol=1e-6)
        np.testing.assert_allclose((eta*KAPPA[:,None]*KAPPA[None,:])[off].mean(),float(z['R_muc']),atol=1e-6)
    np.fill_diagonal(eta,0.)
    return reduction(w), reduction(eta,True)


def draw(ax, coords, refs, origin=(0,0), radius=1., lw=.6, ms=2.):
    origin = np.array(origin)
    c = coords[ORDER]*radius+origin
    colors = COLORS[ORDER]
    circle = plt.Circle(origin,radius,fill=False,color='.78',lw=.45,ls=(0,(2,3)))
    ax.add_patch(circle)
    seg = np.stack([np.tile(origin,(40,1)),c],axis=1)
    ax.add_collection(LineCollection(seg,colors=colors,linewidths=lw,alpha=.76,zorder=2))
    ax.scatter(c[:,0],c[:,1],s=ms,c=colors,linewidths=0,zorder=3,alpha=.9)
    if refs is not None:
        for ref, color, dash in zip(refs,['.27','.55'],[(0,(4,2)),(0,(1,2))]):
            if np.linalg.norm(ref) > .05:
                end = origin + radius*ref
                ax.annotate('',xy=end,xytext=origin,
                    arrowprops=dict(arrowstyle='-|>',color=color,lw=.9,
                                    linestyle=dash,shrinkA=0,shrinkB=0,mutation_scale=7),zorder=4)



STATES = [
    ("I", "Polarization", 0., 0., (.105,.10)),
    ("II", "Discrimination", 0., .8, (.135,.80)),
    ("III", "Consensus", .8, 0., (.80,.105)),
    ("IV", "Frustration", 1., 1., (.90,.91)),
]


def main():
    fits = json.loads((ROOT/'phase_placement.json').read_text())
    fig = plt.figure(figsize=(6.75,2.76),facecolor='white')
    ax = fig.add_axes([.082,.18,.289,.707])
    ticks = [0,.25,.5,.75,1.]
    draw_grid(ax,'positive.npz','',ticks,ticks)
    ax.set_xticklabels(['0','0.25','0.5','0.75','1'])
    ax.set_yticklabels(['0','0.25','0.5','0.75','1'])
    ax.tick_params(pad=2,labelsize=8)
    ax.set_box_aspect(1)
    ax.plot([.72,.72,1],[0,.3,.3],lw=.85,color=INK,ls=(0,(3,2)))
    halo = [pe.withStroke(linewidth=2.3,foreground='white',alpha=.86)]
    for col,(num, name, a,b, pos) in enumerate(STATES):
        ax.text(*pos, '('+num+')', ha='center',va='center',fontweight='bold',
                fontsize=9.0,path_effects=halo)
        for row,(xy,fraction,ref) in enumerate(load_state(a,b)):
            side = .939
            xleft = 2.877+col*0.974
            ybottom = 1.525 if row==0 else .477
            pax = fig.add_axes([xleft/6.75,ybottom/2.76,side/6.75,side/2.76])
            draw(pax, xy, None if ref is None else ref[:1],lw=.48,ms=1.35)
            pax.set(xlim=(-1.08,1.08),ylim=(-1.08,1.08),xticks=[],yticks=[])
            pax.set_aspect('equal')
            print(name, ('opinion','trust')[row], 'fraction of squared norm retained', round(fraction,5))
            for sp in pax.spines.values():
                sp.set_linewidth(.48)
                sp.set_edgecolor('#a5afb9')
            if not row:
                pax.set_title(name+'\n('+num+')',fontsize=7.55,linespacing=1.07,pad=3,weight='bold')
            if not col:
                pax.set_ylabel(['Opinion','Trust'][row],labelpad=3,fontsize=8.8)
    handles = [Line2D([],[],color=COLORS[0],lw=1.65,label='Group A'),
               Line2D([],[],color=COLORS[-1],lw=1.65,label='Group B'),
               Line2D([],[],color='.27',ls=(0,(4,2)),lw=1.,label=r'Group direction $\kappa$')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.71,.037),ncol=3,
               frameon=False,fontsize=8.1,handlelength=1.5,handletextpad=.45,
               columnspacing=1.2,borderpad=.1)
    fig.savefig(ROOT.parent.parent/'figures'/'phase.pdf',dpi=400,
                metadata={'CreationDate':None,'Title':'Collective phases and representative populations'})
    plt.close(fig)
    fig=plt.figure(figsize=(3.25,2.55),facecolor='white')
    bx=fig.add_axes([.18,.176,.80,.784])
    draw_grid(bx,'zoom.npz','',np.arange(8,14)/10,np.arange(-3,4)/10)
    bx.tick_params(pad=2,labelsize=8)
    bx.plot([.72,1,1],[0,0,.3],lw=.9,color=INK,ls=(0,(3,2)),zorder=2)
    for key, label, lx, ly in [
        ('no labels', 'No labels', .86, .114),
        ('labels only', 'Labels only', 1.199, .047),
        ('in-group instruction', 'Favor in-group', .86, -.19),
        ('out-group instruction', 'Favor out-group', .86, .214),
    ]:
        d = fits['fitted: '+key]
        x, y = d['a'], d['b']
        assert d['seeds'] == 20 and d['agenda_consensus'] == [1., 0.]
        bx.plot(x, y, 'o', ms=7.2, markeredgewidth=1.25, mec='white',
                mfc=INK, zorder=5, clip_on=False)
        bx.text(lx, ly+.022, label, ha='center', va='center', fontsize=8.5,
                fontweight='bold')
        bx.text(lx, ly-.025, f'({x:.2f}, {y:.2f})'.replace('-', '−'),
                ha='center', va='center', fontsize=8.25)
        if key == 'no labels' or key == 'labels only':
            start = (lx, ly-.05)
        else:
            start = (lx+.132, ly)
        bx.plot([start[0],x], [start[1],y], lw=.75, color=INK)
    fig.savefig(ROOT.parent.parent/'figures'/'placement.pdf', dpi=400,
                metadata={'CreationDate':None,'Title':'Haiku estimates in the extended phase diagram'})
    plt.close(fig)


if __name__ == '__main__':
    main()
