"""Full vector dynamics at fixed initial mean and variable cross-link dispersion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "channels"))
import simulate as model
from simulate import N, P, HAT, np

SEEDS = np.arange(2026121700, 2026121800)
PAPER = 1/np.sqrt(3)
LUNA = .058627
SD = np.array([0., .03, LUNA, .10, .15, .2, .3, .378, .475, PAPER, .70, .80, 1.])
A = np.array([0., .05, .10, .15, .175, .20, .225, .25, .275, .30, .325,
              .35, .375, .4, .425, .45, .475, .50, .55, .60, .70, HAT,
              .90, 1., 1.2, 1.5, 2.236782])
TIMES = model.TIMES
W, M25, M35 = .614831, .065252, -.055223
MEAN = W*M25 + (1-W)*M35
LABELS = [f"U{s:.6f}" for s in SD] + ["two_centered", "two_observed"]
OFF = ~np.eye(N, dtype=bool)
DATA = HERE/"outcomes.npz"


def priors(unit):
    # unit is the original U[-1,1] matrix. One common quantile per directed link.
    scaled = [unit if sd == PAPER else unit*(np.sqrt(3)*sd) for sd in SD]
    two = np.where(unit > 1-2*W, M25, M35)
    return scaled + [two-MEAN, two]


def advance(evolve, state, X, shifts, schedule, counts, key):
    w, C, mu, V = state
    aw, D = shifts
    steps = len(schedule[0])
    evolve(N, P, P, steps, w, C, mu, V, X, D, *schedule, 1e-12, 1e-12, counts, aw)
    if (counts.any() or not all(np.isfinite(x).all() for x in state)
            or V.min() <= 0 or np.linalg.eigvalsh(C).min() <= 0):
        raise FloatingPointError((key, counts))
    return w @ X.T >= 0


def fresh(w0, mu0):
    return w0.copy(), np.tile(np.eye(P), (N, 1, 1)), mu0.copy(), np.ones_like(mu0)


def final_stats(votes, mu):
    # When the whole agenda shares a partition, its first column identifies both camps.
    s = votes[:, 0]
    same = s[:, None] == s[None, :]
    return (np.count_nonzero((mu < 0) & OFF),
            np.count_nonzero(((mu < 0) == same) & OFF))


def run_seed(seed, evolve):
    w0, unit, X, rng = model.initial(seed)
    block = model.schedule(rng)
    matrix = priors(unit)
    counts = np.zeros(3, dtype=np.int64)
    shape = (len(LABELS), len(A))
    positive = np.empty(shape+(len(TIMES), P), dtype=np.uint8)
    last = np.empty(shape+(N, P), dtype=bool)
    trust = np.empty(shape+(2,), dtype=np.uint16)
    for j, a in enumerate(A):
        shifts = a, np.full_like(unit, a)
        for i, mu0 in enumerate(matrix):
            state = fresh(w0, mu0)
            start = 0
            for k, horizon in enumerate(TIMES):
                end = N*(N-1)*horizon
                votes = advance(evolve, state, X, shifts, tuple(v[start:end] for v in block),
                                counts, (seed, LABELS[i], a, horizon))
                positive[i,j,k] = votes.sum(axis=0)
                start = end
            last[i,j] = votes
            trust[i,j] = final_stats(votes, state[2])
    return positive, np.packbits(last, axis=-2, bitorder="little"), trust


def load():
    with np.load(DATA, allow_pickle=False) as f:
        for name, value in dict(seeds=SEEDS, labels=LABELS, shifts=A, times=TIMES, sd=SD).items():
            np.testing.assert_array_equal(f[name], value)
        positive, packed, trust = (f[k] for k in ("positive", "packed", "trust"))
    shape = (len(SEEDS), len(LABELS), len(A))
    assert positive.shape == shape+(len(TIMES), P) and positive.max() <= N
    assert packed.shape == shape+(N//8, P)
    assert trust.shape == shape+(2,) and trust.max() <= N*(N-1)
    return positive, packed, trust


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cache", type=Path, help="fresh temporary directory for per-seed files")
    parser.add_argument("--verify-seed", type=int, choices=range(len(SEEDS)), metavar="INDEX")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        evolve = model.compile_kernel(tmp)
        if args.verify_seed is not None:
            i = args.verify_seed
            for actual, stored in zip(run_seed(SEEDS[i], evolve), load(), strict=True):
                np.testing.assert_array_equal(actual, stored[i])
            print("Replayed all conditions for", SEEDS[i])
            return
        if args.cache:
            args.cache.mkdir(parents=True, exist_ok=False)
        def one(seed):
            result = run_seed(seed, evolve)
            if args.cache:
                np.savez(args.cache/f"{seed}.npz", *result)
            return result
        start = time.monotonic()
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(one, SEEDS):
                rows.append(result)
                print(f"{len(rows)}/{len(SEEDS)} seeds in {time.monotonic()-start:.1f}s", flush=True)
    positive, packed, trust = (np.stack(values) for values in zip(*rows, strict=True))
    part = DATA.with_suffix(".part")
    with part.open("wb") as f:
        np.savez_compressed(f, seeds=SEEDS, labels=LABELS, shifts=A, times=TIMES, sd=SD,
                            positive=positive, packed=packed, trust=trust)
    part.replace(DATA)


if __name__ == "__main__":
    main()
