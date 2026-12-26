"""Check the principal reported results after regenerating the tables."""
import csv
import json

import numpy as np

from calibrate import HERE, PROMPTS, load_probes, populations


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def main():
    data = load_probes()
    assert len(data["u"]) == 252 and np.isnan(data["prior_rating"]).sum() == 84
    assert len(list(populations())) == 10
    fit = json.loads((HERE / "fits.json").read_text())["a_b"]["params"]
    fields = [fit["a_" + p] for p in PROMPTS] + [fit["b_" + p] for p in PROMPTS[1:]]
    np.testing.assert_allclose(fields, [.8951, 1.2174, 1.1441, 1.1565, -.0580, -.1904, .2128],
                               atol=.001)
    cols = ["persistence","constant_fraction","group_fraction","no_shift","a_only","a_b"]
    scores = {row["population"]:row for row in read("scores.csv")}
    estimates = [[float(scores[s][k]) for k in cols] for s in ("N10", "N40")]
    np.testing.assert_allclose(estimates, [[12.4005, 7.0493, 6.7707, 7.1548, 6.5619, 6.1635],
                                           [6.3807, 4.8111, 5.4781, 4.5399, 4.3338, 4.3159]],
                                atol=.001)
    ratings = [r for r in read("prior_trust.csv") if r["prior"] in ("25", "45")]
    assert [sum(int(r[key]) for r in ratings)
            for key in ("toward", "away", "unchanged")] == [97, 9, 6]
    direct = json.loads((HERE / "literal_opinion.json").read_text())
    assert all(direct["params"]["a_" + p] < 0 for p in PROMPTS)
    np.testing.assert_allclose(direct["train_rmse"], 15.0923, atol=.001)
    literal = json.loads((HERE / "literal_fit.json").read_text())
    np.testing.assert_allclose(literal["params"]["a"], -2.3494, atol=.001)
    folds = read("issue_fits.csv")
    assert len(folds) == 5 and min(float(r["a_" + p]) for r in folds for p in PROMPTS) > 0
    outcomes = [r for r in read("issue_scores.csv") if r["issue"] == "pooled"]
    np.testing.assert_allclose([[float(r[k]) for k in ("no_shift","a_b")] for r in outcomes],
                               [[7.4124,6.4217],[4.6626,4.4927]], atol=.001)
    tr = read("rollouts.csv")
    for model, first, last in [("observed",.971,.997), ("no_shift",.858,1), ("a_b",.851,1),
                               ("constant_fraction",.876,1), ("group_fraction",.910,1)]:
        values = [np.mean([float(row["majority"]) for row in tr
                           if row["model"] == model and int(row["round"]) == n])
                  for n in (39,195)]
        np.testing.assert_allclose(values, [first,last], atol=1e-6)
    print("Verified Haiku probe fits, one-step errors, trust checks, issue folds and rollouts.")


if __name__ == "__main__":
    main()
