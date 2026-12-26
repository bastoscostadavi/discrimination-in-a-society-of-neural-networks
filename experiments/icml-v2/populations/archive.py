"""Extract small numeric replay inputs, optionally rechecking the original archives."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "submissions/icml/analysis"
PILOT = ROOT / "llm-population/single-issue"
CACHE = HERE / "observations.npz"


def extract():
    sys.path.insert(0, str(PILOT))
    from audit import ISSUES, audit

    selected = [f"large{i}" for i in range(5)]
    configs = json.loads((OLD / "calibration/initial.json").read_text())
    views = {row["population"]: row["views"] for row in configs}
    starts = np.asarray([views[k] for k in selected], dtype=np.uint8)
    pars = json.loads((OLD / "agreeableness/fits.json").read_text())["a_only"]["params"]
    shape = (5, 195, 40)
    speaker, issue, after = [np.full(shape, 255, dtype=np.uint8) for _ in range(3)]
    five = {k: [] for k in selected}
    with gzip.open(OLD / "calibration/societies.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["population"] in five:
                assert row["prompt"] == "nolabels"
                five[row["population"]].append(row)
    for seed, name in enumerate(selected):
        current = starts[seed].copy()
        assert len(five[name]) == 195*40
        for t in range(195):
            for row in five[name][40*t:40*(t+1)]:
                r, e, p = (int(row[k]) for k in ("receiver", "speaker", "issue"))
                assert current[r,p] == int(row["before"])
                assert (1 if current[e,p] >= 50 else -1) == int(row["side"])
                assert speaker[seed,t,r] == 255
                speaker[seed,t,r], issue[seed,t,r], after[seed,t,r] = e,p,int(row["after"])
            assert (after[seed,t] <= 100).all()
            current[np.arange(40), issue[seed,t]] = after[seed,t]

    single = np.full((5,39,40), 255, dtype=np.uint8)
    for seed, topic in enumerate(ISSUES):
        exchanges = []
        report = audit(seed, topic, exchanges=exchanges)
        assert report["finished"] and report["csv_rows"] == 40
        assert report["models"] == ["claude-haiku-5-5"]
        assert len(exchanges) == 39*40
        for record in exchanges:
            r,t = record["receiver"], record["round"]-1
            assert speaker[seed,t,r] == record["speaker"]
            before = starts[seed,r,seed] if t == 0 else single[seed,t-1,r]
            assert record["before"] == before
            single[seed,t,r] = record["after"]
    return dict(starts=starts, speaker=speaker, issue=issue, after=after, single=single,
                shift=pars["a_nolabels"], k0=pars["h0"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="recreate the numeric input snapshot")
    args = parser.parse_args()
    data = extract()
    if args.build:
        np.savez_compressed(CACHE, **data)
    with np.load(CACHE) as saved:
        for key,value in data.items():
            np.testing.assert_array_equal(saved[key], value)
    print("Verified 39,000 five-issue updates and 7,800 one-issue responses.")
