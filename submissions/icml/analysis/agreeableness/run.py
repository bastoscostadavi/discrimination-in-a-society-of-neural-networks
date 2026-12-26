"""Estimate one agreement shift from unlabeled Haiku exchanges and test transfer."""
import argparse
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibration"))
import calibrate as c

ISSUES = ("gardens", "trains", "notebooks", "museums", "meetings")
PREDICTORS = ("persistence", "constant_fraction", "no_shift", "a_only")


def fit(probes, keep):
    d = {key: values[keep] for key, values in probes.items()}
    # The first design column of the shared fitter is the no-label indicator.
    # Restrict it to that one column, so no unobserved prompt fields are fitted.
    assert np.all(d["prompt"] == 0) and np.all(d["relation"] == 0)
    with patch.dict(c.NFIELD, a_only=1):
        return {"constant_fraction": c.fit_fraction(d, by_group=False),
                "no_shift": c.fit_model(d, "no_shift"),
                "a_only": c.fit_model(d, "a_only")}


def predictions(fits, populations):
    """Replay true pair histories and prior opinions for every one-step test."""
    samples = []
    for seed, (_, views, _, d) in enumerate(populations):
        assert np.all(d["prompt"] == 0) and np.all(d["relation"] == 0)
        prior, side = d["before"], d["side"]
        data = {"seed": np.full_like(prior, seed), "issue": d["issue"],
                "support": np.where(side > 0, prior, 100 - prior),
                "observed": side * (d["after"] - prior),
                "persistence": np.zeros_like(prior)}
        for key, model in fits.items():
            after = np.stack([row[4] for row in c.predict(model, d, views, observed=True)])
            data[key] = side * (after - prior)
        samples.append(np.rec.fromarrays([v.ravel() for v in data.values()], names=list(data)))
    return np.concatenate(samples)


def score(label, rows):
    return {"sample": label, "n": len(rows),
            **{k: c.rmse(rows[k] - rows["observed"]) for k in PREDICTORS}}


def responses(rows):
    groups = np.digitize(rows["support"], np.arange(10, 100, 10))
    for i in range(10):
        s = rows[groups == i]
        means = [s["observed"][s["seed"] == j].mean() for j in range(5)]
        yield {"lower": 10*i, "upper": 10*(i+1), "n": len(s),
               **{k: s[k].mean() for k in ("support", "observed", "no_shift", "a_only")},
               "seed_min": min(means), "seed_max": max(means)}


def plot(bins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue, orange = "#15293b", "#566a7e", "#0c6b9c", "#c6570a"
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "font.size": 8.0, "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": muted, "axes.linewidth": .55,
                         "xtick.color": muted, "ytick.color": muted,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    fig, ax = plt.subplots(figsize=(3.25, 2.00))
    fig.subplots_adjust(left=.155, right=.957, bottom=.225, top=.975)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d4dfe7", lw=.55)
    ax.tick_params(pad=2)
    t = {k: np.array([b[k] for b in bins]) for k in bins[0]}
    x, y = t["support"], t["observed"]
    ax.vlines(x, t["seed_min"], t["seed_max"], lw=1., color="#7f90a0", zorder=1)
    ax.plot(x, y, "o", color=ink, ms=4.7, mew=.6, mec="white", label="Haiku", zorder=4)
    ax.plot(x, t["a_only"], lw=1.55, color=blue, label=r"$\hat{a}=0.79$")
    ax.plot(x, t["no_shift"], lw=1.45, color=orange, ls=(0, (3.3, 1.7)), label=r"$a=0$")
    ax.set(xlim=(0, 100), ylim=(-1.8, 33.5), xticks=np.arange(0, 101, 20),
           yticks=np.arange(0, 31, 10), xlabel="Prior support for the speaker’s side",
           ylabel="Mean change (points)")
    ax.legend(loc="upper right", frameon=False, handlelength=1.8, handletextpad=.5,
              borderaxespad=0, labelspacing=.35, facecolor="white", framealpha=1)
    fig.savefig(HERE.parents[1] / "figures" / "individual_updates.pdf",
                metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="refit and verify without writing")
    args = parser.parse_args()
    probes = c.load_probes()
    unlabeled = probes["prompt"] == c.PROMPTS.index("nolabels")
    assert unlabeled.sum() == 36
    assert np.isnan(probes["prior_rating"][unlabeled]).sum() == 12
    low = unlabeled & (probes["prior_rating"] < 50)
    assert low.sum() == 16 and (probes["y"][low] > probes["u"][low]).sum() == 13
    pops = sorted((p for p in c.populations() if p[0].startswith("large")), key=lambda p: p[0])
    assert [p[0] for p in pops] == [f"large{i}" for i in range(5)]
    fits = fit(probes, unlabeled)
    rows = predictions(fits, pops)
    assert len(rows) == 39000
    scores = [score("pooled", rows)]
    scores.extend(score(name, rows[rows["seed"] == i]) for i, (name, *_) in enumerate(pops))
    scores.extend([score("opposed", rows[rows["support"] < 50]),
                   score("aligned_or_neutral", rows[rows["support"] >= 50])])
    bins = list(responses(rows))

    # Omit the focal issue during estimation, then score only that issue.
    # Still replay complete histories, including interactions on other issues.
    issue_fits, issue_scores, pooled = {}, [], []
    for i, issue in enumerate(ISSUES):
        model = fit(probes, unlabeled & (probes["issue"] != i))
        issue_fits[issue] = model
        test = predictions(model, pops)
        subset = test[test["issue"] == i]
        issue_scores.append(score(issue, subset))
        pooled.append(subset)
    issue_scores.append(score("pooled", np.concatenate(pooled)))
    assert issue_scores[-1]["n"] == len(rows)

    print("Unlabeled probes:", fits["a_only"]["params"])
    print("Population RMSE:", scores[0])
    print("Held-out issue RMSE:", issue_scores[-1])
    tables = {"scores.csv": scores, "issue_scores.csv": issue_scores, "bins.csv": bins}
    results = {"fits.json": fits, "issue_fits.json": issue_fits}
    if args.check:
        for filename, table in tables.items():
            with (HERE / filename).open() as fh:
                saved = list(csv.DictReader(fh))
            assert len(saved) == len(table)
            for row, current in zip(saved, table):
                for k, value in current.items():
                    if k == "sample":
                        assert row[k] == value
                    else:
                        np.testing.assert_allclose(float(row[k]), value, atol=.001)
        for filename, fit_data in results.items():
            def compare(stored, current):
                if isinstance(current, dict):
                    assert stored.keys() == current.keys()
                    for k in stored:
                        compare(stored[k], current[k])
                else:
                    np.testing.assert_allclose(stored, current, atol=.001)
            compare(json.loads((HERE / filename).read_text()), fit_data)
        print("Reproduced saved fits, errors and response curves.")
        return

    for filename, obj in results.items():
        (HERE / filename).write_text(json.dumps(obj, indent=2) + "\n")
    for filename, table in tables.items():
        with (HERE / filename).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    plot(bins)


if __name__ == "__main__":
    main()
