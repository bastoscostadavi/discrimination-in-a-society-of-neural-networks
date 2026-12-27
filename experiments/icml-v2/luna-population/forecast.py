"""Matched 15-cycle forecasts for draw zero of the raw Luna prior."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POP = HERE.parent / "populations"
VARIANCE = HERE.parent / "variance" / "matched"
sys.path.insert(0, str(POP))
sys.path.insert(0, str(VARIANCE))
import compare
import phase

SHIFT = 0.7919643409896319
CHECKPOINTS = tuple(range(0, 586, 39))
VARIANTS = (("shared_zero", 0., 0., "shared"),
            ("shared_shift", SHIFT, SHIFT, "shared"),
            ("opinion_only", SHIFT, 0., "shared"),
            ("trust_only", 0., SHIFT, "shared"))
HEADER = ["variant", "aw", "am", "scope", "round", "layout", "runs",
          "mean_majority", "consensus_count", "consensus_fraction"]


def compute():
    with np.load(POP / "observations.npz") as archived:
        data = dict(archived)
    layout_rows = []
    aggregate_rows = []
    for variant, aw, am, scope in VARIANTS:
        by_round = {t: [] for t in CHECKPOINTS}
        for seed in range(5):
            initial, partners, topics = compare.design(data, seed, 5)
            # Build the same 40 nested raw-prior draws as phase.py, then retain draw zero.
            raw = phase.prior(partners, seed, "luna_raw", phase.TWO_SD)[:, :, :1]
            repeated_partners = np.tile(partners, (3, 1))
            repeated_topics = np.tile(topics, (3, 1))
            trace = compare.simulate(initial, repeated_partners, repeated_topics,
                                     raw, aw, am, scope)
            for t in CHECKPOINTS:
                counts = trace[t]
                majority = counts.max(axis=-1) / compare.N
                consensus = (counts.max(axis=-1) >= 36).all(axis=0)
                value = (float(majority.mean()), int(consensus.sum()))
                by_round[t].append(value)
                layout_rows.append([variant, f"{aw:.15g}", f"{am:.15g}", scope,
                                    str(t), str(seed), "1", f"{value[0]:.9f}",
                                    str(value[1]), f"{value[1]:.9f}"])
        for t in CHECKPOINTS:
            values = by_round[t]
            assert len(values) == 5
            total_consensus = sum(c for _, c in values)
            aggregate_rows.append([variant, f"{aw:.15g}", f"{am:.15g}", scope,
                                   str(t), "average", "5",
                                   f"{np.mean([m for m, _ in values]):.9f}",
                                   str(total_consensus), f"{total_consensus / 5:.9f}"])
    return [HEADER] + layout_rows, [HEADER] + aggregate_rows


def write(path, rows):
    with path.open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare forecast.csv")
    args = parser.parse_args()
    detail, aggregate = compute()
    rows = detail + aggregate[1:]
    path = HERE / "forecast.csv"
    if args.check:
        with path.open(newline="") as stream:
            assert list(csv.reader(stream)) == rows, "Results differ in forecast.csv"
    else:
        write(path, rows)
    print(("Checked" if args.check else "Wrote"), len(rows) - 1, "layout and average rows")


if __name__ == "__main__":
    main()
