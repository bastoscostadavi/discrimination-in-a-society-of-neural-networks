"""Vote order parameters, portraits, and held-out tests. No trajectory fitting."""
import csv
from pathlib import Path
import sys
import tempfile

from simulate_map import HERE, N, P, SEEDS, model, np, initial, evolve, stats, vote_order


sys.path.insert(0,str(HERE.parent))
from fit import Sample, TEST, uniforms, panel, compile_kernel
from forecast import Layout, fits
sys.path.insert(0,str(HERE.parents[1]/'populations'))
from compare import response

EXAMPLES = {'I':(.10,-.40), 'II':(.40,.60)}

METRICS = ['M','B','B_null','majority','consensus','unanimous','undecided']


def order(s):
    """All nonlinear operations precede averages over populations or trials."""
    s = np.asarray(s, dtype=float)
    assert s.shape[-2:] == (N,P) and np.isin(s,[-1,0,1]).all()
    majority = np.maximum((s>0).mean(-2),(s<0).mean(-2))
    return np.stack([*vote_order(s), majority.mean(-1), majority.min(-1)>=.9, majority.min(-1)==1,
                     (s==0).mean(axis=(-1,-2))],axis=-1)


def write(file, header, rows):
    with (HERE/file).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header)
        for row in rows:
            w.writerow([round(float(v),9) if isinstance(v,(float,np.floating)) else v for v in row])


def theory(kernel, params):
    # Include the exact fitted coordinates at the reference gain, for annotation checks.
    settings = {**EXAMPLES,'origin':(0.,0.),
                **{model:params[model,'both'][:2] for model in ('haiku','luna')}}
    output, saved = [], {}
    for seed in SEEDS:
        start=initial(seed)
        for name,(a,m) in settings.items():
            for t,(w,eta,s) in evolve(kernel,start,a,m):
                output.append((name,seed,a,m,t,*stats(w,eta,s)[:3],*order(s)))
                if seed==SEEDS[0] and name in EXAMPLES and t==500:
                    saved[name+'_opinion']=w
                    saved[name+'_trust']=eta
                    saved[name+'_votes']=s
    np.savez_compressed(HERE/'portraits.npz',**saved)
    write('examples.csv',['setting','seed','a','m','t','T_mu','R_wmu','mean_cosine',*METRICS],output)


def empirical(data, seed):
    x,e,p,y=data
    scores=x[seed].copy()
    yield np.sign(scores-50)
    for topic,after in zip(p[seed],y[seed],strict=True):
        scores[np.arange(N),topic]=after
        yield np.sign(scores-50)


def rollout(data, seed, theta, draws=256):
    """Independent NumPy replay with vote matrices, including round zero."""
    a,m,rate=theta
    layout=Layout(None,data,seed,draws)
    w=np.broadcast_to(layout.x,(draws,N,P)).copy()
    mu=layout.unit-m
    C,V=np.ones_like(w),np.ones_like(mu)
    yield np.sign(w)
    i=np.arange(N)
    for j,p in zip(layout.e,layout.p,strict=True):
        topic=(slice(None),i,p)
        link=(slice(None),i,j)
        s=np.where(w[:,j,p]>=0,1,-1)
        c,v=C[topic], V[link]
        gc,gv=np.sqrt(1+c),np.sqrt(1+v)
        h=s*w[topic]/gc+a
        k=mu[link]/gv
        fw,fc=response(h,k)
        fm,fv=response(k,h)
        w[topic]+=rate*s*c/gc*fw
        C[topic]+=c**2/(1+c)*fc
        mu[link]+=rate*v/gv*fm
        V[link]+=v**2/(1+v)*fv
        yield np.sign(w)


def observations_and_predictions(params):
    results=[]
    with (HERE.parent/'curves.csv').open() as f:
        curves=list(csv.DictReader(f))
    for name in ('haiku','luna'):
        data=panel(name)
        for rule in ('observed','both','trust','baseline'):
            seeds=range(5) if rule=='observed' else TEST
            paths=[]
            for seed in seeds:
                if rule=='observed':
                    seq=np.stack([order(s) for s in empirical(data,seed)])
                else:
                    theta=params[name,rule] if rule!='baseline' else (0.,0.,1.)
                    seq=np.stack([order(s).mean(axis=0) for s in rollout(data,seed,theta)])
                paths.append(seq)
                results += [(name,rule,seed,t,*v) for t,v in enumerate(seq)]
            pooled=np.mean(paths[-2:],axis=0)
            if rule!='baseline':
                expected=[float(r['mean_majority']) for r in curves if r['model']==name and r['rule']==rule]
                np.testing.assert_allclose(pooled[1:,3],expected,atol=6e-9,rtol=0)
    write('dynamics.csv',['model','rule','seed','round',*METRICS],results)


def conditional(kernel,params):
    """Observed and predicted movement in points toward the actual speaker."""
    rows=[]
    for name in ('haiku','luna'):
        data=panel(name)
        test=Sample(kernel,data,TEST,data[1].shape[1],uniforms(48,909))
        preds={spec:test.predict(spec,params[name,spec]) for spec in ('both','trust','shift')}
        with (HERE.parent/'test.csv').open() as f:
            scores=list(csv.DictReader(f))
        for rule,pred in preds.items():
            actual=next(r for r in scores if r['model']==name and r['rule']==rule and
                        r['layout']=='pooled' and r['sample']=='all')
            np.testing.assert_allclose(np.sqrt(np.mean((pred-test.y)**2)),float(actual['rmse']),atol=1e-6)
        for label,sl in (('first',slice(0,39)),('later',slice(39,None)),('all',slice(None))):
            u=test.u[...,sl]
            for low in range(0,100,10):
                keep=(u>=low)&(u<(low+10 if low<90 else 101))
                if not keep.any():
                    continue
                delta=lambda y: (y[...,sl]-u)[keep].mean()
                rows.append((name,label,low,int(keep.sum()),u[keep].mean(),delta(test.y),*(delta(y) for y in preds.values())))
    write('updates.csv',['model','visit','lower','n','support','observed','both','trust','shift'],rows)


if __name__=='__main__':
    params=fits()
    with tempfile.TemporaryDirectory() as tmp:
        theory(model.compile_kernel(tmp),params)
        conditional(compile_kernel(tmp),params)
    observations_and_predictions(params)
