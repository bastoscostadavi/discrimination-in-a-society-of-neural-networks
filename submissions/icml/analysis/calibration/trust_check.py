"""Check how prior trust ratings relate to the direction of movement.

The joint fit here reproduces the alternative literal-trust observation model.
Its objective, shared a, and split trust gains differ from the behavioral fit.
"""
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from calibrate import FIELD, HERE, load_probes, modulation, probit, rmse, save_csv


def summarize(d):
    rows = []
    for t in (25, 45, 65, None):
        test = d["prior_rating"]
        mask = np.isnan(test) if t is None else test == t
        step = d["y"][mask] - d["u"][mask]
        rows.append(dict(prior=t if t is not None else "first", n=len(step),
                         toward=int((step > 0).sum()), away=int((step < 0).sum()),
                         unchanged=int((step == 0).sum()), mean_step=float(step.mean())))
    return rows


def matched_fit(d):
    """Refit the same seven free fields using the same opinion target.

    With the supplied rating used directly on repeat encounters, trust learning
    plays no role. Only first contacts use the fitted stranger prior.
    """
    prior = d["prior_rating"]
    h = probit(d["u"])
    c = d["prompt"]
    marker = np.isnan(prior)
    literal = -probit(np.where(marker, 50., prior))

    def residual(v):
        hm = np.where(marker, v[-1], literal)
        x = h + v[:4][c] + np.r_[0., v[4:7]][c] * d["relation"]
        return 100 * ndtr(h + v[-2] * modulation(x, hm)) - d["y"]

    rng = np.random.default_rng(1)
    best = None
    for _ in range(30):
        start = rng.uniform([-2] * 7 + [.1, -2], [2] * 7 + [3, 1])
        fit = least_squares(residual, start, bounds=([-4] * 7 + [0, -3], [4] * 7 + [8, 3]),
                            max_nfev=2000)
        if best is None or fit.cost < best.cost:
            best = fit
    names = FIELD + ("alpha_w", "h0")
    return dict(params=dict(zip(names, best.x.tolist())), train_rmse=rmse(best.fun))


def literal_fit(d):
    first = np.isnan(d["prior_rating"])
    h = probit(d["u"])
    prior = -probit(np.where(first, 50., d["prior_rating"]))

    def residual(v):
        a, b_labels, b_in, b_out, aw, first_gain, repeat_gain, h0 = v
        b = np.array([0., b_labels, b_in, b_out])[d["prompt"]]
        x = h + a + b * d["relation"]
        m = np.where(first, h0, prior)
        y = 100 * ndtr(h + aw * modulation(x, m))
        t = 100 * ndtr(-(m + np.where(first, first_gain, repeat_gain) * modulation(m, x)))
        return np.concatenate([y - d["y"], t - d["new_rating"]])

    lo = [-4] * 4 + [0] * 3 + [-3]
    hi = [4] * 4 + [8] * 3 + [3]
    rng = np.random.default_rng(0)
    best = None
    for i in range(25):
        start = ([0.] * 8 if i == 0 else rng.uniform(
            [-2] * 4 + [0.05] * 3 + [-1], [2] * 4 + [2.] * 3 + [1]))
        start = np.clip(start, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        fit = least_squares(residual, start, bounds=(lo, hi), max_nfev=3000)
        if best is None or fit.cost < best.cost:
            best = fit
    names = ("a", "b_labels", "b_in", "b_out", "alpha_w",
             "alpha_mu_first", "alpha_mu_repeat", "h0")
    return dict(params=dict(zip(names, best.x.tolist())), joint_rmse=rmse(best.fun))


if __name__ == "__main__":
    d = load_probes()
    save_csv("prior_trust.csv", summarize(d))
    (HERE / "literal_opinion.json").write_text(json.dumps(matched_fit(d), indent=2) + "\n")
    (HERE / "literal_fit.json").write_text(json.dumps(literal_fit(d), indent=2) + "\n")
