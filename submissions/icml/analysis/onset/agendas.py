"""Paired multi-issue experiment with shared vs issue-specific trust.

Run python3 agendas.py to rebuild agendas.csv, or add --check for cached
verification only. Opinion vectors, opinion covariance and agenda geometry
are always shared. The clocks count exchanges per ordered pair, over all issues.
Long continuations have blank shared-trust fields, and give each issue the
same mean number of trust updates as a shared link had over the first 500.
"""
import argparse
import csv
import ctypes
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import tempfile

for name in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent / 'phase'
HAT = json.loads((HERE.parent / 'agreeableness/fits.json').read_text())['a_only']['params']['a_nolabels']
VALUES = (.30, .40, HAT)
SEEDS = range(2026121700, 2026121740)
TIMES = (5, 10, 50, 500)
EXTENDED = (.40, HAT)
END = 2500
N, P = 40, 5
PAIRS = N * (N - 1)
METRICS = ['mean_majority', 'min_majority', 'mean_trust', 'consensus']
SAFETY = ['psd_clips', 'z_floor', 'v_floor']
FIELDS = ['N', 'P', 'seed', 'a', 'time'] + METRICS + SAFETY + ['shared_' + k for k in METRICS]


def read(path):
    with path.open() as f:
        return [{k: float(v) if v else None for k, v in row.items()} for row in csv.DictReader(f)]


def metrics(run):
    votes = (run.w @ run.X.T >= 0).mean(axis=0)
    majority = np.maximum(votes, 1 - votes)
    trust = 1 - 2 * ndtr(run.mu / np.sqrt(1 + run.V))
    return [majority.mean(), majority.min(), trust[~np.eye(N, dtype=bool)].mean(),
            int(majority.min() >= .90)]


def simulate(case, run_type, split_kernel):
    seed, a = case
    shared, split = (run_type(a, 0., seed) for _ in range(2))
    for field in ('w', 'C', 'mu', 'V', 'X', 'D'):
        np.testing.assert_array_equal(getattr(shared, field), getattr(split, field))
    for field in ('mu', 'V'):
        setattr(split, field, np.repeat(getattr(shared, field)[:, :, None], P, axis=2))
    schedule = shared.schedule(TIMES[-1] * PAIRS)
    for x, y in zip(schedule, split.schedule(TIMES[-1] * PAIRS)):
        np.testing.assert_array_equal(x, y)
    start, rows = 0, []
    for t in TIMES:
        stop = t * PAIRS
        steps = tuple(z[start:stop] for z in schedule)
        shared.evolve(stop - start, steps)
        split_kernel(N, P, P, stop - start, split.w, split.C, split.mu, split.V,
                     split.X, split.D, *steps, split.s.z_floor, split.s.v_floor, split.counts)
        if shared.counts.any() or split.counts.any():
            raise RuntimeError((seed, a, t, shared.counts, split.counts))
        rows.append([N, P, seed, a, t, *metrics(split), *split.counts, *metrics(shared)])
        start = stop
    if a in EXTENDED:
        # The RNGs agree at t=500. Draw only the suffix; asking for a longer
        # schedule at initialization would change emitter and issue prefixes.
        del schedule, steps
        for _ in range(TIMES[-1], END, TIMES[-1]):
            nsteps = TIMES[-1] * PAIRS
            split_kernel(N, P, P, nsteps, split.w, split.C, split.mu, split.V,
                         split.X, split.D, *split.schedule(nsteps), split.s.z_floor,
                         split.s.v_floor, split.counts)
        if split.counts.any():
            raise RuntimeError((seed, a, END, split.counts))
        rows.append([N, P, seed, a, END, *metrics(split), *split.counts, *([None]*4)])
    return rows


@contextmanager
def kernels():
    sys.path.insert(0, str(PHASE))
    import dynamics
    with tempfile.TemporaryDirectory() as tmp:
        dynamics.ROOT = Path(tmp)
        # Only change the two trust addresses. The bias is still per pair.
        source = (PHASE / 'kernel.cpp').read_text()
        for var in ('mu', 'V'):
            old = var + '[r*N+e]'
            if source.count(old) != 2:
                raise RuntimeError('Unexpected kernel layout for ' + var)
            source = source.replace(old, var + '[(r*N+e)*P+p]')
        (Path(tmp) / 'split.cpp').write_text(source)
        for path in (PHASE / 'kernel.cpp', Path(tmp) / 'split.cpp'):
            subprocess.run(['c++', '-O3', '-shared', '-fPIC', '-o',
                            str(Path(tmp) / (path.stem + '.so')), str(path)], check=True)
        split_kernel = ctypes.CDLL(str(Path(tmp) / 'split.so')).evolve
        split_kernel.argtypes = dynamics.kernel().argtypes
        split_kernel.restype = None
        yield dynamics.Run, split_kernel


def rebuild():
    with kernels() as (run_type, split_kernel):
        with ThreadPoolExecutor(max_workers=3) as pool:
            groups = pool.map(lambda case: simulate(case, run_type, split_kernel),
                              [(s, a) for s in SEEDS for a in VALUES])
            rows = [r for group in groups for r in group]
    with (HERE / 'agendas.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(FIELDS)
        writer.writerows(rows)


def check():
    rows = read(HERE / 'agendas.csv')
    refs = read(HERE / 'channels.csv')
    shared = {(r['seed'], r['a'], r['time']): r for r in refs
              if r['a'] == r['a_opinion'] and r['a'] in VALUES}
    fitted = [r for r in read(HERE / 'matched.csv') if r['a'] == HAT]
    assert len(fitted) == len(SEEDS) * len(TIMES)
    for r in fitted:
        ref = shared[r['seed'], HAT, r['time']]
        np.testing.assert_allclose([r[k] for k in METRICS], [ref[k] for k in METRICS],
                                   rtol=0, atol=1e-12)
    assert len(shared) == len(VALUES) * len(TIMES) * len(SEEDS)
    assert len(rows) == len(shared) + len(EXTENDED) * len(SEEDS)
    for row in rows:
        assert row['N'] == N and row['P'] == P
        assert all(row[k] == 0 for k in SAFETY)
        assert .5 <= row['min_majority'] <= row['mean_majority'] + 1e-12 <= 1 + 1e-12
        assert -1 <= row['mean_trust'] <= 1
        assert row['consensus'] == int(row['min_majority'] >= .9)
        if row['time'] == END:
            assert row['a'] in EXTENDED and all(row['shared_' + k] is None for k in METRICS)
            continue
        ref = shared.pop((row['seed'], row['a'], row['time']))
        assert ref['N'] == N and ref['P'] == P and all(ref[k] == 0 for k in SAFETY)
        np.testing.assert_allclose([row['shared_' + k] for k in METRICS],
                                   [ref[k] for k in METRICS], rtol=0, atol=1e-12)
    assert not shared
    endpoint = {500: {.30: .605250, .40: .637625, HAT: .846375},
                2500: {.40: .638000, HAT: .846375}}
    print('a time | shared: mean majority, consensus, trust | per issue: same metrics')
    for a in VALUES:
        for t in (TIMES + (END,) if a in EXTENDED else TIMES):
            group = [r for r in rows if r['a'] == a and r['time'] == t]
            assert {r['seed'] for r in group} == set(SEEDS)
            if t in endpoint:
                assert all(r['consensus'] == 0 for r in group)
                np.testing.assert_allclose(np.mean([r['mean_majority'] for r in group]),
                                           endpoint[t][a], rtol=0, atol=1e-12)
            print(f'{a:.6f} {t:3}', end='')
            for prefix in ('shared_', ''):
                if t == END and prefix:
                    print(' |               —            ', end='')
                    continue
                m, _, trust, rate = np.mean([[r[prefix + k] for k in METRICS] for r in group], axis=0)
                print(f' | {m:.6f} {round(len(group)*rate):2}/{len(group)} {trust:+.6f}', end='')
            print()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true', help='Use saved tables without compilation or runs')
    if not cli.parse_args().check:
        rebuild()
    check()
