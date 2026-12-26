"""Replay matched schedules under alternative initial distrust distributions."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
POPULATIONS = HERE.parent / "populations"
sys.path.insert(0, str(POPULATIONS))
import compare

DRAWS = 40
ROUNDS = (39, 78, 195)
LEVELS = np.arange(-5, 6, 2) / 6


def priors(partners, seed):
    """Use the same uniform sample for continuous and quantized directed links."""
    uniform = compare.prior(partners, DRAWS, seed)
    # Split [-1,1] into six equal intervals and replace each draw by its midpoint.
    bins = np.searchsorted(np.arange(-2, 3) / 3, uniform, side="right")
    midpoint = LEVELS[bins]
    yield "uniform", 0., uniform
    # Exactly zero distrust is deterministic. Count each layout only once.
    yield "zero", 0., np.zeros_like(uniform[:, :, :1])
    for delta in (0., -.15, .15):
        mu = midpoint + delta
        mu[compare.I, compare.I] = 0.
        yield "six_levels", delta, mu


def forecasts(data):
    fitted = float(data["shift"])
    outcomes = defaultdict(list)
    for seed in range(5):
        initial, partners, topics = compare.design(data, seed, 5)
        w0 = compare.ROOT2 * ndtri(initial[..., None]/100)

        def check_neutral(t, w, C, mu, V):
            # Trust can move at the first encounter. Opinions cannot move
            # until another message arrives from a previously seen speaker.
            if t < 39:
                np.testing.assert_array_equal(w, w0)
                np.testing.assert_array_equal(C, np.ones_like(C))

        for name, delta, mu in priors(partners, seed):
            first = None
            for shift, scope in ((0., "shared"), (fitted, "shared"), (fitted, "frozen")):
                votes = compare.simulate(
                    initial, partners, topics, mu, shift, shift, scope,
                    verify=check_neutral if name == "zero" else None,
                )
                if scope == "frozen":
                    np.testing.assert_array_equal(votes[:40], first)
                    if name == "zero":
                        assert np.all(votes == votes[0])
                elif shift == fitted:
                    first = votes[:40].copy()
                for t in ROUNDS:
                    # Keep one vector of five majority counts per draw and layout.
                    outcomes[name, delta, shift, scope, t].append(votes[t].max(axis=-1))

    for (name, delta, shift, scope, t), samples in outcomes.items():
        assert len(samples) == 5
        counts = np.concatenate(samples, axis=1)
        consensus = int((counts.min(axis=0) >= 36).sum())
        yield [name, f"{delta:.2f}", f"{shift:.9f}", scope, str(t), str(counts.shape[1]),
               f"{counts.mean()/compare.N:.9f}", str(consensus),
               f"{consensus/counts.shape[1]:.9f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="repeat simulations and check saved results")
    args = parser.parse_args()
    path = HERE / "forecast.csv"
    table = [["prior", "mu_offset", "shift", "trust", "round", "runs",
              "mean_majority", "consensus_count", "consensus_fraction"]]
    with np.load(POPULATIONS / "observations.npz") as archive:
        table.extend(forecasts(dict(archive)))
    assert len(table) == 46
    if args.check:
        with path.open() as f:
            assert list(csv.reader(f)) == table, "Mismatch in forecast.csv"
    else:
        with path.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(table)
    print("Checked" if args.check else "Wrote", len(table)-1, "conditions in forecast.csv")


if __name__ == "__main__":
    main()
