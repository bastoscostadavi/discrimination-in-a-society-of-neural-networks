"""Simulate the (a,m) plane with the reference Bayesian update and 40 agents."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'channels'))
import simulate as model
from simulate import N, P, K, np
from scipy.special import ndtr

A = np.round(np.arange(0., 1.001, .05), 3)
M = np.round(np.arange(-.9, 2.101, .1), 3) + 0.
SEEDS = tuple(range(2026121800, 2026121812))
TIMES = (10, 50, 500)
OFF = ~np.eye(N, dtype=bool)


def initial(seed):
    # The kernel evolves only the P active directions. Restore the other K-P
    # coordinates for all cosine overlaps and all opinion-vector portraits.
    w0, unit, x, rng = model.initial(seed)
    source = np.random.default_rng(seed)
    w = source.normal(size=(N,K))
    np.testing.assert_array_equal(source.uniform(-1, 1, (N,N)), unit)
    agenda = source.normal(size=(P,K))
    agenda /= np.linalg.norm(agenda,axis=1,keepdims=True)
    q = np.linalg.svd(agenda, full_matrices=False)[2].T
    np.testing.assert_allclose(w @ q, w0, atol=1e-12)
    np.testing.assert_allclose(agenda @ q, x, atol=1e-12)
    return w, w0, q, unit, x, model.schedule(rng)


def fields(state, start):
    w, _, mu, v = state
    raw, w0, q, _, x, _ = start
    opinion = raw + (w-w0) @ q.T
    trust = 1 - 2*ndtr(mu/np.sqrt(1+v))
    np.fill_diagonal(trust, 0.)
    votes = np.where(w @ x.T >= 0, 1, -1)
    return opinion, trust, votes


def vote_order(votes):
    """Squared vote margins and the off-diagonal squared covariances."""
    means = votes.mean(axis=-2)
    centered = votes-means[...,None,:]
    cov = centered.swapaxes(-1,-2) @ centered/N
    mask = ~np.eye(P,dtype=bool)
    variance = np.diagonal(cov,axis1=-2,axis2=-1)
    null = (variance[...,None,:]*variance[..., :,None])[...,mask].mean(-1)/(N-1)
    return (means**2).mean(-1), (cov[...,mask]**2).mean(-1), null


def stats(w, trust, votes):
    u = w / np.linalg.norm(w, axis=1, keepdims=True)
    rho = u @ u.T
    majority = .5 + .5*abs(votes.mean(0))
    camps = np.all((votes==votes[0]).all(1) | (votes==-votes[0]).all(1))
    return (trust[OFF].mean(), (trust*rho)[OFF].mean(), rho[OFF].mean(),
            abs(votes.mean(0)).mean(), majority.mean(), float(min(majority)>=.9),
            float(camps and min(majority)<1), float(min(majority)==1), *vote_order(votes))


def evolve(kernel, start, a, m):
    _, w0, _, unit, x, schedule = start
    state = (w0.copy(), np.tile(np.eye(P), (N,1,1)), unit-m, np.ones_like(unit))
    shift = np.full_like(unit, a)
    counts = np.zeros(3, dtype=np.int64)
    prev = 0
    for time in TIMES:
        stop = time*N*(N-1)
        kernel(N,P,P,stop-prev,*state,x,shift,*(y[prev:stop] for y in schedule),
               1.e-12,1.e-12,counts,a)
        assert not counts.any() and np.isfinite(state[0]).all() and np.isfinite(state[2]).all()
        yield time, fields(state,start)
        prev = stop


KEYS = ('T_mu','R_wmu','mean_cosine','vote_alignment','mean_majority','consensus','opposite_camps','unanimous','M','B','B_null')


def worker(kernel, seed):
    start = initial(seed)
    out = np.empty((len(A),len(M),len(TIMES),len(KEYS)))
    for i,a in enumerate(A):
        for j,m in enumerate(M):
            for t,(_,values) in enumerate(evolve(kernel,start,a,m)):
                out[i,j,t] = stats(*values)
    print('Finished seed', seed, flush=True)
    return out


def run(kernel, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = np.stack(list(pool.map(lambda seed: worker(kernel,seed),SEEDS)))
    with (HERE/'map.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['a','m','t','n',*KEYS,'T_mu_sd'])
        for i,a in enumerate(A):
            for j,m in enumerate(M):
                for t,time in enumerate(TIMES):
                    cell=values[:,i,j,t]
                    writer.writerow([a,m,time,len(SEEDS),*np.round(cell.mean(0),8),
                                     round(float(cell[:,0].std(ddof=1)),8)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(model.compile_kernel(tmp),args.workers)
