"""Offline checks for the main figures. Run after measure.py and plot.py."""
import numpy as np
from measure import HERE, SEEDS, EXAMPLES, order, fits, panel, empirical
from simulate_map import A, M, N, P, TIMES, stats


def table(path):
    return np.genfromtxt(HERE/path, delimiter=',', names=True, dtype=None, encoding='utf8')


def check_switches(name, sample):
    """Verify first-contact trials directly against the recorded ratings."""
    from data import observations
    before, after, _ = observations(sample)
    records = table("switching.csv")
    group = records[records["model"]==name]
    assert len(group)==10 and set(group["seed"])=={3,4}
    for row in group:
        k, lower = row["seed"], row["lower"]
        u, y = before[k,:39], after[k,:39]
        keep = (u>=lower)&(u<lower+10)
        assert keep.sum()==row["n"]
        assert (y[keep]>50).sum()==row["switched"]
        assert (y[keep]==50).sum()==row["undecided"]
        assert 0 <= row["expected"] <= row["n"]
    near = group[group["lower"]==40]
    ref = {"haiku":(209,197,195.770833333,711,391,436.708333333),
           "luna":(320,79,17.604166667,1527,79,17.604166667)}
    values=[g[key].sum() for g in (near,group) for key in ("n","switched","expected")]
    np.testing.assert_allclose(values,ref[name],atol=5e-8,rtol=0)


def check_population_fits():
    """Match each simulation to the unrounded fit for its one population."""
    estimates = table('../sensitivity.csv')
    simulations = table('population_fits.csv')
    assert len(simulations) == 10 * len(SEEDS)
    for name in ('haiku', 'luna'):
        for index in range(5):
            def select(data):
                return data[(data['model']==name) & (data['case']==f'layout_{index}')]
            fit, = select(estimates)
            group = select(simulations)
            np.testing.assert_array_equal(group['seed'], SEEDS)
            assert np.all(group['a']==fit['a']) and np.all(group['m']==fit['mean_trust'])
            assert np.all(group['t']==500) and np.all(group['unanimous']==1)
            assert np.all(group['M']==1) and np.all(group['B']==0)


def check():
    check_population_fits()
    data = table('map.csv')
    assert len(data)==len(A)*len(M)*len(TIMES)
    np.testing.assert_allclose(np.array([data[k] for k in ['a','m','t']]).T,
                               [(a,m,t) for a in A for m in M for t in TIMES])
    assert np.all(data['n']==len(SEEDS))
    for k in ['M','B','B_null','mean_majority','consensus','unanimous','opposite_camps']:
        assert ((data[k]>=0)&(data[k]<=1)).all()
    assert (np.abs(data['T_mu'])<=1).all() and (data['unanimous']<=data['consensus']).all()
    late=data[data['t']==500]
    assert (late['T_mu']<.05).sum()==73 and late['B'][late['T_mu']<.05].min()>.877
    assert (late['T_mu']>.95).sum()==460 and late['M'][late['T_mu']>.95].min()>.953
    # Figure 1 uses full opinion overlaps, with initial distrust on the x-axis.
    high=late['mean_cosine']>.4
    assert high.sum()==475 and late['M'][high].min()>.85
    np.testing.assert_allclose([late['mean_cosine'].min(),late['mean_cosine'].max()],
                               [-.01047172,.62275553],atol=1e-8)
    ex=table('examples.csv')
    portraits=np.load(HERE/'portraits.npz')
    for k,(a,m) in {**EXAMPLES,'origin':(0.,0.)}.items():
        for t in TIMES:
            cell,=data[(data['a']==a)&(data['m']==m)&(data['t']==t)]
            sub=ex[(ex['setting']==k)&(ex['t']==t)]
            np.testing.assert_array_equal(sub['seed'], SEEDS)
            for metric in ['T_mu','R_wmu','mean_cosine','M','B','B_null','consensus','unanimous']:
                np.testing.assert_allclose(cell[metric],sub[metric].mean(),atol=6e-9)
        if k in EXAMPLES:
            w,e,s=(portraits[k+'_'+f] for f in ('opinion','trust','votes'))
            np.testing.assert_allclose(stats(w,e,s)[:3],[sub[0][f] for f in ('T_mu','R_wmu','mean_cosine')],atol=1e-9)
            np.testing.assert_allclose(order(s)[:2],[sub[0][f] for f in ('M','B')])
    v=portraits['I_votes']
    shuffled=np.random.default_rng(42).permuted(v,axis=0)
    np.testing.assert_equal(v.sum(0),shuffled.sum(0))
    np.testing.assert_allclose(order(v)[:3],[.0225,.95550625,.02450016],atol=1e-8)
    np.testing.assert_allclose(order(shuffled)[:2],[.0225,.03775625])
    # Test the analytic permutation null on a population including undecided agents.
    rng=np.random.default_rng(27)
    votes=rng.integers(-1,2,(N,P))
    perm=rng.permuted(np.broadcast_to(votes,(10000,N,P)),axis=1)
    np.testing.assert_allclose(order(perm)[:,1].mean(),order(votes)[2],atol=.0002)
    curves=table('../curves.csv')
    dyn=table('dynamics.csv')
    updates=table('updates.csv')
    for name in ('haiku','luna'):
        sub=ex[ex['setting']==name]
        a,m,_=fits()[name,'both']
        assert min(-late['m']) < -m < max(-late['m']) and min(A) < a < max(A)
        assert (sub['a']==a).all() and (sub['m']==m).all()
        assert sub['unanimous'][sub['t']==500].sum()==len(SEEDS)
        sample=panel(name)
        check_switches(name,sample)
        # Section 7 counts all five populations, including the training runs.
        endpoints = []
        for seed in range(5):
            observed=dyn[(dyn['model']==name)&(dyn['rule']=='observed')&(dyn['seed']==seed)]
            votes = np.stack(list(empirical(sample,seed)))
            assert len(votes)-1 == (195 if name == 'haiku' else 390)
            endpoints.append(votes[[0, -1]].sum(axis=1))
            truth=order(votes)
            for i,metric in enumerate(['M','B','B_null','majority','consensus','unanimous','undecided']):
                np.testing.assert_allclose(observed[metric],truth[:,i],atol=1.e-9)
        # One decision per population and issue. A tie at 50 contributes zero.
        initial, final = np.stack(endpoints, axis=1)
        assert initial.shape == (5, P) and np.all(initial != 0)
        unanimous = np.abs(final) == N
        minority_won = unanimous & (initial * final < 0)
        counts = (unanimous.sum(), minority_won.sum())
        assert counts == {'haiku': (24, 8), 'luna': (13, 6)}[name]
        print(f'{name}: initial minority won {counts[1]} of {counts[0]} unanimous decisions.')
        first=updates[(updates['model']==name)&(updates['visit']=='first')]
        assert len(first)==10 and first['n'].sum()==2*39*40
        for rule in ['observed','both','trust']:
            runs=dyn[(dyn['model']==name)&(dyn['rule']==rule)&(dyn['seed']>=3)]
            orig=curves[(curves['model']==name)&(curves['rule']==rule)]
            np.testing.assert_allclose(runs['majority'].reshape(2,-1).mean(0)[1:],orig['mean_majority'],atol=6e-9)
            if rule!='trust':
                assert (runs['consensus'][runs['round']==runs['round'].max()]==(name=='haiku')).all()
    for fig in ['phase_vectors','vote_structure','forecast_order']:
        assert (HERE/(fig+'.pdf')).read_bytes().startswith(b'%PDF-')
    print('Verified the phase grid, projections source data, shuffle, individual updates, switches and held-out trajectories.')


if __name__=='__main__':
    check()
