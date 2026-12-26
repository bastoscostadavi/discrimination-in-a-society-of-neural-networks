"""Refit while omitting each focal issue in turn, and score just that issue."""
from calibrate import fit_all, load_probes, populations, save_csv, score

import numpy as np


def main():
    d, societies = load_probes(), list(populations())
    folds, results = [], []
    for issue in range(5):
        mask = d["issue"] != issue
        training = {k: v[mask] for k, v in d.items()}
        fits = fit_all(training)
        errors = score(fits, societies, issue=issue)
        folds.append(dict(issue=issue, probes=int(mask.sum()), **fits["a_b"]["params"]))
        for size in ("N10", "N40"):
            results.append(dict(issue=issue, population=size, **errors[size]))
    for size in ("N10", "N40"):
        rows = [r for r in results if r["population"] == size]
        n = sum(r["n"] for r in rows)
        pooled = {key: np.sqrt(sum(r["n"] * r[key]**2 for r in rows) / n)
                  for key in rows[0] if key not in {"issue", "population", "n"}}
        results.append(dict(issue="pooled", population=size, n=n, **pooled))
    save_csv("issue_fits.csv", folds)
    save_csv("issue_scores.csv", results)


if __name__ == "__main__":
    main()
