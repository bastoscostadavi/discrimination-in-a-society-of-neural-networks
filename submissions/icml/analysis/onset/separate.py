"""Sweep agreeableness with issue-specific trust. Use --check for cached results."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from agendas import HERE, SEEDS, N, P, PAIRS, SAFETY, METRICS, kernels, metrics, read
import numpy as np

GRID = (0., .2, .5, .6, .7, .8, .85, .9, .95, 1., 1.05, 1.1, 1.2, 1.3)
ISSUES = [f'majority_{i}' for i in range(P)]
TARGET = HERE / 'separate.csv'


def simulate(case, run_type, kernel):
    seed, a = case
    run = run_type(a, 0., seed)
    run.mu = np.repeat(run.mu[:, :, None], P, axis=2)
    run.V = np.repeat(run.V[:, :, None], P, axis=2)
    steps = 500 * PAIRS
    kernel(N, P, P, steps, run.w, run.C, run.mu, run.V, run.X, run.D,
           *run.schedule(steps), run.s.z_floor, run.s.v_floor, run.counts)
    if run.counts.any():
        raise RuntimeError((seed, a, run.counts))
    votes = (run.w @ run.X.T >= 0).sum(axis=0)
    return [N, P, seed, a, 500, *metrics(run), *run.counts, *np.maximum(votes, N-votes)/N]


def rebuild():
    with kernels() as (run_type, kernel), ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda case: simulate(case, run_type, kernel),
                             [(s, a) for s in SEEDS for a in GRID]))
    with TARGET.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['N', 'P', 'seed', 'a', 'time'] + METRICS + SAFETY + ISSUES)
        writer.writerows(rows)


def check():
    rows = read(TARGET)
    assert len(rows) == len(SEEDS) * len(GRID)
    for r in rows:
        assert (r['N'], r['P'], r['time']) == (N, P, 500)
        assert all(r[k] == 0 for k in SAFETY) and -1 <= r['mean_trust'] <= 1
        m = np.array([r[k] for k in ISSUES])
        assert np.all((m >= .5) & (m <= 1)) and np.allclose(m*N, np.rint(m*N))
        assert r['consensus'] == int(m.min() >= .9)
        np.testing.assert_allclose([r['mean_majority'], r['min_majority']],
                                   [m.mean(), m.min()], rtol=0, atol=1e-12)
    print('a  mean majority  Pr(one issue)  Pr(one issue)^P  consensus count')
    by_seed = []
    product = []
    for a in GRID:
        group = sorted((r for r in rows if r['a'] == a), key=lambda r: r['seed'])
        assert {r['seed'] for r in group} == set(SEEDS)
        m = np.array([[r[k] for k in ISSUES] for r in group])
        prob = (m >= .9).mean()
        count = int(sum(r['consensus'] for r in group))
        by_seed.append([r['consensus'] for r in group])
        product.append(prob**P)
        print(f'{a:4.2f} {m.mean():.6f} {prob:.3f} {prob**P:.4f} {count:2}/{len(group)}')

    def midpoint(curve):
        j = np.flatnonzero(curve >= .5)[0]
        return np.interp(.5, curve[j-1:j+1], GRID[j-1:j+1])

    # Descriptive comparison only: the marginal and joint fractions come
    # from the same populations, and issues share an opinion covariance.
    votes = np.array(by_seed)
    joint = votes.mean(axis=1)
    error = np.abs(joint - product)
    print('All-issue midpoint, empirical marginal^P midpoint, max gap:',
          midpoint(joint), midpoint(np.array(product)), error.max())
    rng = np.random.default_rng(46471)
    sampled = votes[:, rng.integers(len(SEEDS), size=(2000, len(SEEDS)))].mean(axis=2).T
    mids = [midpoint(y) for y in sampled if y[0] < .5 <= y.max()]
    print('Paired seed bootstrap of all-issue midpoint, valid samples and SE:',
          len(mids), np.std(mids))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true')
    if not cli.parse_args().check:
        rebuild()
    check()
