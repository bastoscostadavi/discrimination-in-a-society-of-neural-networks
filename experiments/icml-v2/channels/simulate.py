"""Paired crossed interventions in the full vector dynamics. No external data needed."""
import os
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
N, K, P = 40, 30, 5
HAT = 0.7919643409896319   # original 36-probe scalar fit
OPINION = np.array([0., .2, .3, .4, .6, HAT, 1.2])
TRUST = np.array([0., .1, .2, .25, .3, .35, .4, .5, .6, HAT])
TIMES = np.array([5, 10, 50, 500])
SEEDS = np.arange(2026121700, 2026121740)
FILE = HERE / "votes.npz"
LONG_FILE = HERE / "continued.npz"
LONG_TIMES = np.arange(500, 5001, 500)
LONG_OPINION = np.array([0., HAT])
LONG_TRUST = np.array([.3, HAT])


def compile_kernel(directory):
    target = Path(directory) / "channels.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-shared", "-fPIC",
                    "-o", str(target), str(HERE / "channels.cpp")], check=True)
    evolve = ct.CDLL(str(target)).evolve
    floating = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    evolve.argtypes = ([ct.c_int]*3 + [ct.c_long] + [floating]*6 + [integer]*3
                       + [ct.c_double]*2 + [integer, ct.c_double])
    evolve.restype = None
    return evolve


def initial(seed):
    # Same order of draws as SocietyBatch(..., f_d=1) and onset/simulate.py.
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(N, K))
    mu = rng.uniform(-1., 1., size=(N, N))
    X = rng.normal(size=(P, K))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    rng.random(N)  # dummy draws for the original receiver flags
    # Orthogonal residuals never change or affect the agenda votes.
    Q = np.linalg.svd(X, full_matrices=False)[2].T
    return w @ Q, mu, np.ascontiguousarray(X @ Q), rng


def schedule(rng):
    steps = N * (N-1) * TIMES[-1]
    r = rng.integers(N, size=steps)
    e = rng.integers(N-1, size=steps)
    e += e >= r
    p = rng.integers(P, size=steps)
    return r, e, p


def simulate_seed(seed, evolve, longer=False):
    w0, mu0, X, rng = initial(seed)
    opinion, trust, times = ((LONG_OPINION, LONG_TRUST, LONG_TIMES) if longer else
                             (OPINION, TRUST, TIMES))
    output = np.empty((len(opinion), len(trust), len(times), N, P), dtype=bool)
    states = {}
    for i, aw in enumerate(opinion):
        for j, am in enumerate(trust):
            states[i,j] = (w0.copy(), np.tile(np.eye(P), (N, 1, 1)), mu0.copy(),
                           np.ones_like(mu0), np.full_like(mu0, am))
    start = 0
    counts = np.zeros(3, dtype=np.int64)
    for k, horizon in enumerate(times):
        if start % TIMES[-1] == 0:
            block = schedule(rng)
        offset = N * (N-1) * (start % TIMES[-1])
        steps = N * (N-1) * (horizon-start)
        r, e, p = (a[offset:offset+steps] for a in block)
        assert len(r) == steps
        for (i,j), (w, C, mu, V, D) in states.items():
            evolve(N, P, P, steps, w, C, mu, V, X, D, r, e, p,
                   1e-12, 1e-12, counts, opinion[i])
            if (np.any(counts) or not all(np.isfinite(a).all() for a in (w, C, mu, V))
                    or V.min() <= 0 or np.linalg.eigvalsh(C).min() <= 0):
                raise FloatingPointError((seed, opinion[i], trust[j], horizon, counts))
            output[i, j, k] = w @ X.T >= 0
        start = horizon
    return np.packbits(output, axis=-2, bitorder="little")


def read_votes(longer=False):
    path, opinion, trust, times = ((LONG_FILE, LONG_OPINION, LONG_TRUST, LONG_TIMES)
                                   if longer else (FILE, OPINION, TRUST, TIMES))
    with np.load(path, allow_pickle=False) as archive:
        for k, x in dict(seeds=SEEDS, opinion=opinion, trust=trust, time=times).items():
            np.testing.assert_array_equal(archive[k], x)
        votes = np.unpackbits(archive["packed"], axis=-2, count=N, bitorder="little")
    assert votes.shape == (len(SEEDS), len(opinion), len(trust), len(times), N, P)
    return votes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-seed", type=int, choices=range(len(SEEDS)), metavar="INDEX",
                        help="resimulate a single seed index against the archive")
    parser.add_argument("--long", action="store_true",
                        help="continue four selected cells through 5,000 exchanges per pair")
    args = parser.parse_args()
    path, opinion, trust, times = ((LONG_FILE, LONG_OPINION, LONG_TRUST, LONG_TIMES)
                                   if args.long else (FILE, OPINION, TRUST, TIMES))
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        evolve = compile_kernel(temp)
        if args.verify_seed is not None:
            i = args.verify_seed
            current = simulate_seed(SEEDS[i], evolve, args.long)
            with np.load(path) as archive:
                np.testing.assert_array_equal(current, archive["packed"][i])
            print("Reproduced votes for", SEEDS[i])
            return
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(lambda seed: simulate_seed(seed, evolve, args.long), SEEDS):
                results.append(result)
                print(f"{len(results)}/{len(SEEDS)} seeds complete", flush=True)
    with path.with_suffix(".part").open("wb") as handle:
        np.savez_compressed(handle, packed=np.stack(results), seeds=SEEDS,
                            opinion=opinion, trust=trust, time=times)
    path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    main()
