"""Check the analytical predictions, full-model sweeps and update interventions."""
from pathlib import Path
from math import sqrt
import json
import numpy as np
from law import probability, crossing
root=Path(__file__).resolve().parent

def data(name):
    f=root/('../slice/replicates.csv' if name=='original' else name+'.csv')
    arr=np.genfromtxt(f,delimiter=',',names=True)
    if name=='original':
        return np.column_stack([np.full(len(arr),40),np.full(len(arr),5),arr['seed'],arr['a'],arr['exchanges_per_pair'],arr['mean_majority'],arr['min_majority'],arr['mean_trust'],arr['consensus']])
    assert all(np.all(arr[k]==0) for k in ('psd_clips','z_floor','v_floor'))
    fields = list(arr.dtype.names[:9])
    if name=='channels':
        fields.append('a_opinion')
    return np.column_stack([arr[k] for k in fields])

def series(p,n=40,h=500):
    name='sizes' if n!=40 else 'original' if p==5 else 'test' if p in (2,4,8) else 'issues'
    arr=data(name)
    arr=arr[(arr[:,0]==n)&(arr[:,1]==p)&(arr[:,4]==h)]
    a=np.unique(arr[:,3])
    runs=24 if name=='issues' else 40
    assert len(arr)==len(a)*runs
    assert all(len(set(arr[arr[:,3]==v,2]))==runs for v in a)
    votes=np.array([arr[arr[:,3]==v,8] for v in a])
    return a,votes

def median(a,y):
    # First crossing, interpolating only between consecutive observations.
    j=np.flatnonzero(y>=.5)[0]
    return np.interp(.5,y[j-1:j+1],a[j-1:j+1])

def fit_value():
    return json.loads((root.parent/'agreeableness/fits.json').read_text())['a_only']['params']['a_nolabels']

def check_interventions(matched, original):
    """Equal shifts in the split kernel must reproduce the unsplit trajectories."""
    runs = data('channels')
    times = [5, 10, 50, 500]
    seeds = np.arange(2026121700, 2026121740)
    expected = {0: (0,0,0), .2: (0,5,3), .3: (0,26,25), .4: (0,38,39)}
    ah = runs[:,3].max()
    np.testing.assert_allclose(ah, fit_value(), atol=1e-6)
    expected[ah] = (0,40,40)
    print('Shift, consensus counts at 500 for opinions only, trust only, both')
    for a in np.unique(runs[:,3]):
        counts = []
        for index, (aw, at) in enumerate(((a,0), (0,a), (a,a))):
            rows = runs[(runs[:,3]==at) & (runs[:,9]==aw), :9]
            np.testing.assert_array_equal(rows[:,2], np.repeat(seeds,len(times)))
            np.testing.assert_array_equal(rows[:,4], np.tile(times,len(seeds)))
            end = rows[rows[:,4]==500]
            counts.append(int(end[:,8].sum()))
            if a==ah:
                assert rows[rows[:,4]==10,8].sum()==(0,40,34)[index]
                np.testing.assert_allclose(end[:,5].mean(), (.5475,1,1)[index])
            if index==2:
                base = matched if a==ah else original
                ref = base[(base[:,3]==a) & np.isin(base[:,4],times)]
                np.testing.assert_allclose(rows, ref, atol=1e-8, rtol=1e-9)
        assert counts[0]==0
        if a in expected:
            assert tuple(counts)==expected[a]
        print(round(a,5),*counts)
    single = data('single')
    one = single[single[:,4]==500]
    five = matched[(matched[:,4]==500) & (matched[:,3]>0)]
    np.testing.assert_array_equal(one[:,2],seeds)
    np.testing.assert_allclose(one[:,3],ah)
    assert np.all(one[:,1]==1) and one[:,8].sum()==13
    assert np.all(five[:,6]==1) and len(five)==40
    assert round(float(probability(ah,1)),3)==.504 and probability(ah,5)>.999
    print('Full-model consensus at the fitted value, P=1 and P=5:',13,40)

def main():
    rng=np.random.default_rng(46471)
    print('N, P, runs, predicted a50, observed a50, scaled observed, 10-90 width [model, measured], bootstrap SE of a50')
    for n,p in [(40,j) for j in (1,2,3,4,5,8,10)]+[(20,5),(80,5)]:
        x,y=series(p,n)
        m=y.mean(axis=1)
        mid=median(x,m)
        nrep=y.shape[1]
        ids=rng.integers(nrep,size=(2000,nrep))
        ms=y[:,ids].mean(axis=2).T
        boot=np.array([median(x,yy) for yy in ms if yy[0]<.5<=yy.max()])
        print(n,p,nrep,*(round(v,4) for v in
          (crossing(.5,p,n),mid,mid*sqrt(p),crossing(.9,p,n)-crossing(.1,p,n),
           np.interp(.90,m,x)-np.interp(.10,m,x) if m.max()>=.9 else np.nan,boot.std())))
    r=data('matched')
    original=data('original')
    for t in (5,10,50,500):
        b=r[(r[:,3]==0)&(r[:,4]==t)]
        j=original[(original[:,3]==0)&(original[:,4]==t)]
        np.testing.assert_allclose(b,j,atol=1e-7)
        c=r[(r[:,3]>0)&(r[:,4]==t)]
        np.testing.assert_allclose(c[:,3],fit_value(),atol=1e-6)
        print('No shift and fitted at time',t,b[:,8].sum(),c[:,8].sum(),c[:,5].mean())
    print('At the fit, fast trust, P=5',probability(fit_value()))
    check_interventions(r,original)
    # Independent check of finite-N mixture by sampling random signs and margins.
    for n in (9,10,40):
        z=rng.normal(size=(120000,n))/sqrt(2)
        pos=z>0
        tie=(2*pos.sum(axis=1)==n)
        winner=2*pos.sum(axis=1)>n
        # At exact tie the weakest side loses one member if any can switch.
        winner[tie]=~pos[tie][np.arange(tie.sum()),abs(z[tie]).argmin(axis=1)]
        for a in (0,.35,.65,.8,1.1):
            dissent=((pos!=winner[:,None])&(abs(z)>a)).sum(axis=1)
            q=probability(a,1,n)
            assert abs((dissent<=n//10).mean()-q)<.006
    print('Exact law agrees with random-start sampling.')
if __name__=='__main__': main()
