"""Regenerate the finite-time sweeps or check the fitted Haiku coordinates."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from dynamics import Run

ROOT = Path(__file__).resolve().parent
FIELDS = ('T_mu', 'R_wmu', 'R_muc', 'agenda_consensus')


def evaluate(spec):
    a, b, seed = spec
    run = Run(a, b, seed)
    run.evolve(500 * 40 * 39)
    z = run.metrics()
    return [z[key] for key in FIELDS]


def sweep(name, workers):
    # Positive slice of the full [-1,1]^2 grid, retaining its seed schedule.
    if name == 'positive':
        a = b = np.linspace(-1., 1., 201)[100:]
        seeds = 202611150 + np.arange(100,201)[:,None] * 201 + np.arange(100,201)
    else:
        a = np.arange(72, 133, 2) / 100.
        b = np.arange(-30, 31, 2) / 100.
        seeds = 202612170 + np.arange(len(a) * len(b)).reshape(len(b),len(a))
    specs = [(x, y, int(seeds[i, j])) for i, y in enumerate(b) for j, x in enumerate(a)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate, specs, chunksize=4))
    measurements = np.array(results).T.reshape(len(FIELDS), len(b), len(a))
    np.savez_compressed(ROOT/f'{name}.npz', a=a, b=b, **dict(zip(FIELDS, measurements)))
    print(f'{name}: {len(specs)} simulations')
    for k, v in zip(FIELDS, measurements):
        print(k, v.min(), v.max())


def check(workers):
    fits = json.loads((ROOT/'phase_placement.json').read_text())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, d in fits.items():
            if not label.startswith('fitted'):
                continue
            specs = [(d['a'], d['b'], 20261118+i) for i in range(d['seeds'])]
            rows = np.array(list(pool.map(evaluate, specs)))
            print(label, 'mean ± SD', rows.mean(axis=0), rows.std(axis=0), flush=True)
            np.testing.assert_allclose(rows.mean(axis=0), [d[k][0] for k in FIELDS], atol=1e-7)
            np.testing.assert_allclose(rows.std(axis=0), [d[k][1] for k in FIELDS], atol=1e-7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['zoom', 'positive', 'check'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.mode == 'check':
        check(args.workers)
    else:
        sweep(args.mode, args.workers)
