"""Replay the fixed individual-response fit by issue on the two held-out layouts."""
import argparse
import csv
import tempfile

import numpy as np

from data import HERE, observations, panel
from fit import TEST, save
from forecast import Layout, fits, load

ISSUES = ("gardens", "trains", "notebooks", "museums", "meetings")


def compute(kernel):
    estimates = fits()
    with (HERE / "rollouts.csv").open() as file:
        summary = {(r["model"], r["rule"], r["layout"]): r for r in csv.DictReader(file)}
    rows = []
    for name in ("haiku", "luna"):
        data = panel(name)
        actual = observations(data)[2][list(TEST)]
        samples = np.stack([Layout(kernel, data, seed, 256).simulate(
            "both", estimates[name, "both"], 256) for seed in TEST])
        for layout, idx in [("pooled", slice(None))] + [
                (str(seed), slice(i, i+1)) for i, seed in enumerate(TEST)]:
            for t, key in ((38, "mean39"), (-1, "last")):
                predicted = samples[idx, :, t].mean(axis=(0, 1))
                observed = actual[idx, t].mean(axis=0)
                for rule, values in (("both", predicted), ("observed", observed)):
                    np.testing.assert_allclose(
                        values.mean(), float(summary[name, rule, layout][key]), atol=1e-8)
                for issue, pred, obs in zip(ISSUES, predicted, observed, strict=True):
                    rows.append(dict(model=name, layout=layout, issue=issue,
                                     round=39 if t == 38 else actual.shape[1],
                                     predicted=pred, observed=obs))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        results = compute(load(tmp))
    if parser.parse_args().check:
        with (HERE / "issues.csv").open() as file:
            for row, saved in zip(results, csv.DictReader(file), strict=True):
                for key, value in row.items():
                    if key in ("predicted", "observed"):
                        np.testing.assert_allclose(value, float(saved[key]), atol=1e-8)
                    else:
                        assert str(value) == saved[key]
        print("Verified held-out forecasts for all five issues.")
    else:
        save("issues.csv", results)
