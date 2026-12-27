"""Matched shared-shift phase sweep over raw distrust priors."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POP = HERE.parents[1] / "populations"
FORECAST = HERE.parents[1] / "initial-trust" / "forecast.csv"
sys.path.insert(0, str(POP))
import compare

SD = (0., .058627, .2, .378, 1/np.sqrt(3), .8, 1.)
SHIFTS = (0., .1, .2, .3, .4, .5, .6, .7919643409896319, 1., 1.2, 2.236782)
CHECKPOINTS = (39, 78, 195)
WEIGHT = .614831
MU25, MU35 = .065252, -.055223
MEAN = WEIGHT * MU25 + (1-WEIGHT) * MU35
TWO_SD = np.sqrt(WEIGHT * (1-WEIGHT)) * (MU25 - MU35)


def prior(partners, seed, kind, sd):
    # compare.prior produces the exact 40 nested U[-1,1] directed-link draws
    # used by forecast.py. Transform them without changing their ordering.
    u = compare.prior(partners, 40, seed)
    if kind == "uniform":
        return (u * (np.sqrt(3) * sd)) if sd else np.zeros_like(u[..., :1])
    if kind == "luna_raw":
        return np.where(u > 1 - 2 * WEIGHT, MU25, MU35)
    if kind == "luna_centered":
        return np.where(u > 1 - 2 * WEIGHT, MU25 - MEAN, MU35 - MEAN)
    raise ValueError(kind)


def simulate():
    # Value arrays are retained by layout to ensure CSV aggregation is transparent.
    summaries = defaultdict(list)
    layout_rows = []
    with np.load(POP / "observations.npz") as data:
        data = dict(data)
    for seed in range(5):
        initial, partners, topics = compare.design(data, seed, 5)
        for kind, level in [("uniform", sd) for sd in SD] + [("luna_raw", TWO_SD), ("luna_centered", TWO_SD)]:
            mu = prior(partners, seed, kind, level)
            for shift in SHIFTS:
                trace = compare.simulate(initial, partners, topics, mu, shift, shift, "shared")
                for round_ in CHECKPOINTS:
                    counts = trace[round_]
                    majority = counts.max(axis=-1) / compare.N  # issue x draw
                    consensus = (counts.max(axis=-1) >= 36).all(axis=0)
                    key = (kind, level, shift, round_)
                    summaries[key].append((float(majority.mean()), int(consensus.sum())))
                    layout_rows.append([kind, f"{level:.9f}", f"{shift:.15g}", str(round_),
                                        str(seed), str(majority.shape[1]),
                                        f"{majority.mean():.9f}", str(consensus.sum()),
                                        f"{consensus.mean():.9f}"])
    aggregate = []
    for (kind, level, shift, round_), layouts in summaries.items():
        assert len(layouts) == 5
        runs = 5 if level == 0 else 200
        aggregate.append([kind, f"{level:.9f}", f"{shift:.15g}", str(round_), "5", str(runs),
                          f"{np.mean([m for m, _ in layouts]):.9f}",
                          str(sum(c for _, c in layouts)),
                          str(sum(c > 0 for _, c in layouts)),
                          str(sum(c == runs//5 for _, c in layouts))])
    return aggregate, layout_rows


def check_forecast(aggregate):
    with FORECAST.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in aggregate:
        kind, level, shift, round_ = row[:4]
        if kind != "uniform" or float(level) not in (0., round(1/np.sqrt(3),9)):
            continue
        if not (np.isclose(float(shift), 0.) or
                np.isclose(float(shift), .7919643409896319)):
            continue
        ref = next(r for r in rows if r["prior"] == ("zero" if float(level)==0 else "uniform")
                   and r["trust"] == "shared"
                   and int(r["round"]) == int(round_)
                   and np.isclose(float(r["shift"]), float(shift)))
        assert row[5] == ref["runs"]
        assert row[6] == ref["mean_majority"], (row, ref)
        assert row[7] == ref["consensus_count"], (row, ref)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved CSVs")
    args = parser.parse_args()
    aggregate, layouts = simulate()
    check_forecast(aggregate)
    agg = [["prior", "sd", "shift", "round", "layouts", "runs", "mean_majority",
            "consensus_count", "layouts_with_consensus", "layouts_all_consensus"]] + aggregate
    detail = [["prior", "sd", "shift", "round", "layout", "runs", "mean_majority",
               "consensus_count", "consensus_fraction"]] + layouts
    for name, table in (("summary.csv", agg), ("by_layout.csv", detail)):
        path = HERE / name
        if args.check:
            with path.open(newline="") as f:
                assert list(csv.reader(f)) == table, f"Mismatch in {name}"
        else:
            write_csv(path, table)
    print(("Checked" if args.check else "Wrote"), len(aggregate), "aggregate conditions and",
          len(layouts), "layout rows; forecast overlap matches")


if __name__ == "__main__":
    main()
