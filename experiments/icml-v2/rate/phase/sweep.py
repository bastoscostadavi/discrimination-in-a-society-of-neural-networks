"""Matched mean-trust and shared-shift phase sweep for the vector model."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "channels"))
import simulate as model
from simulate import N, P, np

SEEDS = np.arange(2026121800, 2026121820)
MEAN_TRUST = np.r_[np.arange(0, .751, .05), np.arange(1.,2.51,.25)]
SHIFT = np.r_[-.25, -.125, np.arange(0.,.501,.05), .6, .7, .8, .9, 1.]
TIMES = np.array([10, 500])
CONSENSUS_VOTES = 36
OFF = ~np.eye(N, dtype=bool)
OUT = HERE / "phase.csv"


def stats(votes, mu):
    # Consensus means at least 36 of 40 agents agree on every issue.
    positive = votes.sum(axis=0)
    consensus = bool(np.all(np.maximum(positive, N-positive) >= CONSENSUS_VOTES))
    # Exact two-camp diagnostic, matching the variance experiment definition.
    first = votes[:, 0]
    same = first[:, None] == first[None, :]
    patterns = np.all(votes == votes[0], axis=1) | np.all(votes == ~votes[0], axis=1)
    two = bool(patterns.all() and first.any() and (~first).any())
    trusted_partition = float(np.mean((mu < 0)[OFF] == same[OFF]))
    return consensus, float(np.mean(np.maximum(positive, N-positive) / N)), two, trusted_partition


def simulate_seed(seed, evolve):
    w0, unit, X, rng = model.initial(int(seed))
    schedule = model.schedule(rng)
    rows = []
    for mean_trust in MEAN_TRUST:
        mu0 = unit - mean_trust
        for a in SHIFT:
            state = (w0.copy(), np.tile(np.eye(P), (N, 1, 1)), mu0.copy(), np.ones_like(mu0))
            start = 0
            for time in TIMES:
                steps = N * (N-1) * int(time-start)
                offset = N * (N-1) * int(start)
                counts = np.zeros(3, dtype=np.int64)
                evolve(N, P, P, steps, *state, X, np.full_like(unit, a),
                       *(x[offset:offset+steps] for x in schedule), 1e-12, 1e-12,
                       counts, a)
                assert not counts.any() and np.isfinite(state[0]).all() and np.isfinite(state[2]).all()
                votes = state[0] @ X.T >= 0
                c, majority, two, trusted = stats(votes, state[2])
                rows.append((mean_trust, a, int(time), int(c), majority, int(two), trusted))
                start = int(time)
    return rows


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return mid-half, mid+half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be between 1 and 4")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        evolve = model.compile_kernel(tmp)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            per_seed = list(pool.map(lambda s: simulate_seed(s, evolve), SEEDS))
    grouped = {}
    for rows in per_seed:
        for row in rows:
            grouped.setdefault(row[:3], []).append(row[3:])
    with OUT.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mean_initial_trust", "shared_shift_a", "exchanges_per_directed_pair", "seeds",
                         "consensus_count", "consensus_fraction", "wilson95_low", "wilson95_high",
                         "mean_majority_fraction", "exact_two_camp_count", "mean_trust_partition_match"])
        for (mean_trust, a, time), values in sorted(grouped.items()):
            k = sum(v[0] for v in values)
            lo, hi = wilson(k, len(values))
            writer.writerow([f"{mean_trust:.6f}", f"{a:.6f}", time, len(values), k,
                             f"{k/len(values):.6f}", f"{lo:.6f}", f"{hi:.6f}",
                             f"{np.mean([v[1] for v in values]):.6f}", sum(v[2] for v in values),
                             f"{np.mean([v[3] for v in values]):.6f}"])
    print(f"Wrote {OUT} with {len(SEEDS)} matched seeds")


if __name__ == "__main__":
    main()
