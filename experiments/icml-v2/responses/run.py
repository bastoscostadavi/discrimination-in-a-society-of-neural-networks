"""Fit scalar response models from isolated probes, then test independent populations."""

import argparse
import csv
import gzip
import io
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

from extract import DATA, NAMES, subset, table

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ISSUES = ("gardens", "trains", "notebooks", "museums", "meetings")
N, CYCLE, ROUNDS = 40, 39, 195


def probit(u):
    return ndtri(np.clip(u / 100, .005, .995))


def response(x, y):
    a, b = ndtr(x), ndtr(y)
    return (1 - 2*b) * np.exp(-x*x/2) / (np.sqrt(2*np.pi) * np.maximum(a+b-2*a*b, 1e-12))


@dataclass(frozen=True)
class Rule:
    a_w: float = 0.
    a_mu: float = 0.
    alpha_w: float = 0.
    alpha_mu: float = 0.
    h0: float = 0.
    rate: float | None = None

    def predict(self, u, k):
        if self.rate is not None:
            return u + self.rate * (100-u)
        h = probit(u)
        return 100 * ndtr(h + self.alpha_w * response(h + self.a_w, k))

    def trust(self, u, k):
        return k + self.alpha_mu * response(k, probit(u) + self.a_mu)


def rmse(errors):
    return np.sqrt(np.mean(np.square(errors)))


def load_inputs():
    files = ("probes.csv", "societies.csv.gz", "initial.json", "reference.json")
    records = {name: (DATA / name).read_bytes() for name in files}
    records["societies.csv.gz"] = gzip.decompress(records["societies.csv.gz"])
    return records


def load_probes(inputs):
    rows = list(csv.DictReader(io.StringIO(inputs["probes.csv"].decode())))
    p = {col: np.array([float(r[col] or "nan") for r in rows])
         for col in ("u", "y", "history1", "history2")}
    assert len(rows) == 36 and np.isnan(p["history1"]).sum() == 12
    return p


def probe_errors(rule, p):
    k = np.full(p["u"].shape, rule.h0)
    for name in ("history1", "history2"):
        valid = np.isfinite(p[name])
        k[valid] = rule.trust(p[name][valid], k[valid])
    return rule.predict(p["u"], k) - p["y"]


def fit(p, channels, fixed=False):
    """Optimize only free coordinates. A shared shift uses one free coefficient."""
    names = list(channels) + ["alpha_w"] + ([] if fixed else ["alpha_mu"]) + ["h0"]
    limits = {"alpha_w": (0., 8.), "alpha_mu": (0., 8.), "h0": (-3., 3.)}
    bounds = np.array([limits.get(n, (-4., 4.)) for n in names]).T

    def make_rule(v):
        params = dict(zip(names, v))
        if "shared" in params:
            params["a_w"] = params["a_mu"] = params.pop("shared")
        return Rule(**params)

    rng = np.random.default_rng(1)
    best = None
    for i in range(30):
        fields = rng.uniform(-2, 2, len(channels)).tolist() if i else [0.] * len(channels)
        start = fields + rng.uniform(.1, 3., 1 if fixed else 2).tolist() + [rng.uniform(-2, 1)]
        fitted = least_squares(lambda v: probe_errors(make_rule(v), p),
                               start, bounds=bounds, max_nfev=2000)
        if fitted.success and (best is None or fitted.cost < best.cost):
            best = fitted
    if best is None:
        raise ArithmeticError("No fit converged")
    return make_rule(best.x)


def models(inputs, p):
    reference = json.loads(inputs["reference.json"])
    rules = {"persistence": Rule(rate=0.)}
    room = 100 - p["u"]
    rate = np.clip(room @ (p["y"] - p["u"]) / (room @ room), 0., 1.)
    np.testing.assert_allclose(rate, reference["constant_fraction"]["rates"][0])
    rules["fraction"] = Rule(rate=rate)
    for key, old, channels in [("zero", "no_shift", ()), ("shared", "a_only", ("shared",))]:
        fitted = fit(p, channels)
        params = reference[old]["params"].copy()
        a = params.pop("a_nolabels", 0.)
        archived = Rule(a_w=a, a_mu=a, **params)
        for field in ("a_w", "a_mu", "alpha_w", "alpha_mu", "h0"):
            np.testing.assert_allclose(getattr(fitted, field), getattr(archived, field), atol=.0001)
        np.testing.assert_allclose(rmse(probe_errors(fitted, p)), reference[old]["train_rmse"],
                                   atol=.0001)
        # Use exact original coefficients for the archival replay.
        rules[key] = archived
    rules["frozen"] = replace(rules["shared"], alpha_mu=0.)
    rules["fixed_zero"] = fit(p, (), fixed=True)
    rules["fixed_shift"] = fit(p, ("a_w",), fixed=True)
    rules["opinion_only"] = fit(p, ("a_w",))
    rules["trust_only"] = fit(p, ("a_mu",))
    rules["separate"] = fit(p, ("a_w", "a_mu"))
    return rules


def populations(inputs):
    starts = json.loads(inputs["initial.json"])
    initial = np.array([starts[name] for name in NAMES], float)
    assert initial.shape == (5, N, 5)
    records = {name: [] for name in NAMES}
    for row in csv.DictReader(io.StringIO(inputs["societies.csv.gz"].decode())):
        records[row["population"]].append(row)
    d = {key: np.array([[int(r[key]) for r in records[name]] for name in NAMES])
         .reshape(len(NAMES), ROUNDS, N)
         for key in ("receiver", "speaker", "issue", "side", "before", "after")}
    i, j, t = d["receiver"], d["speaker"], d["issue"]
    assert np.all(np.sort(i, axis=2) == np.arange(N))
    assert np.all(np.sort(j, axis=2) == np.arange(N))
    assert np.all((t >= 0) & (t < len(ISSUES)))
    # Verify that first/return splits are exactly determined by round number.
    pairs = (N*i + j).reshape(len(NAMES), -1, N*CYCLE)
    off_diag = np.arange(N*N).reshape(N, N)[~np.eye(N, dtype=bool)]
    assert np.all(np.sort(pairs, axis=2) == off_diag)
    return initial, d


def simulate(initial, schedule, rule, observed=None):
    """Synchronous rounds. Without a replay record the only inputs are the schedule and start."""
    views = initial.copy()
    latent = np.full((len(initial), N, N), rule.h0)
    group = np.arange(len(initial))[:, None]
    ratings, votes = [], []
    meetings = (schedule[key].swapaxes(0, 1) for key in ("receiver", "speaker", "issue"))
    for r, (i, e, p) in enumerate(zip(*meetings)):
        side = np.where(views[group, e, p] >= 50, 1, -1)
        prior = views[group, i, p]
        u = np.where(side > 0, prior, 100-prior)
        k = latent[group, i, e]
        y = rule.predict(u, k)
        latent[group, i, e] = rule.trust(u, k)
        after = np.where(side > 0, y, 100-y)
        ratings.append(after)
        if observed is not None:
            assert np.array_equal(side, observed["side"][:, r])
            assert np.array_equal(prior, observed["before"][:, r])
            after = observed["after"][:, r]
        views[group, i, p] = after
        votes.append(np.stack([(views > 50).sum(1), (views < 50).sum(1)], axis=-1))
    return np.stack(ratings, axis=1), np.stack(votes, axis=1)


def sample_masks(d):
    support = np.where(d["side"] > 0, d["before"], 100-d["before"])
    first = np.broadcast_to((np.arange(ROUNDS) < CYCLE)[None, :, None], support.shape)
    opposed = support < 50
    previous = np.full((len(NAMES), N, N), -1)
    other = np.zeros_like(first)
    for r in range(2*CYCLE):
        pair = np.arange(len(NAMES))[:, None], d["receiver"][:, r], d["speaker"][:, r]
        if r >= CYCLE:
            other[:, r] = previous[pair] != d["issue"][:, r]
        previous[pair] = d["issue"][:, r]
    return {"all": np.ones_like(first), "first": first, "repeat": ~first,
            "opposed": opposed, "first_opposed": first & opposed,
            "repeat_opposed": ~first & opposed, "second_other_issue": other,
            "second_other_issue_opposed": other & opposed}


def score(predictions, d):
    masks = sample_masks(d)
    delta = d["side"] * (d["after"] - d["before"])
    for name in ("pooled", *NAMES):
        for key, mask in masks.items():
            if name != "pooled":
                mask = mask & (np.arange(len(NAMES))[:, None, None] == NAMES.index(name))
            errors = {k: rmse((y-d["after"])[mask]) if mask.any() else ""
                      for k, y in predictions.items()}
            yield dict(population=name, sample=key, n=mask.sum(), toward=(delta[mask]>0).sum(),
                       away=(delta[mask]<0).sum(), **errors)


def outcomes(paths):
    summary, curves, seeds = [], [], []
    truth = paths["observed"]
    target = truth.max(-1).mean(-1) / N
    target_winners = np.sign(truth[:, -1, :, 0] - truth[:, -1, :, 1])
    assert np.all(target_winners != 0)
    for name, votes in paths.items():
        majority = votes.max(-1) / N
        means = majority.mean(-1)
        consensus = majority.min(-1) >= .9
        winners = np.sign(votes[:, -1, :, 0] - votes[:, -1, :, 1])
        correct = winners == target_winners
        summary.append(dict(model=name, mean39=means[:, 38].mean(), mean195=means[:, -1].mean(),
                            consensus39=consensus[:, 38].sum(), consensus195=consensus[:, -1].sum(),
                            trajectory_mae_pp=100*np.mean(np.abs(means-target)),
                            winner_hits=correct.sum(), ties=(winners==0).sum()))
        for r in range(ROUNDS):
            curves.append(dict(model=name, round=r+1, mean=means[:, r].mean(),
                               minimum=means[:, r].min(), maximum=means[:, r].max(),
                               n_consensus=consensus[:, r].sum()))
        for j, pop in enumerate(NAMES):
            hits = np.flatnonzero(consensus[j])
            failures = np.flatnonzero(~consensus[j])
            sustained = failures[-1]+2 if len(failures) else 1
            seeds.append(dict(model=name, population=pop, mean39=means[j, 38],
                              mean195=means[j, -1], min195=majority[j,-1].min(),
                              first90=hits[0]+1 if len(hits) else "",
                              sustained90=sustained if sustained <= ROUNDS else "",
                              winner_hits=correct[j].sum(), **dict(zip(ISSUES, winners[j]))))
    return {"rollouts": summary, "trajectories": curves, "endpoints": seeds}


def analyze(inputs):
    probes = load_probes(inputs)
    rules = models(inputs, probes)
    initial, d = populations(inputs)
    schedule = {key: d[key] for key in ("receiver", "speaker", "issue")}
    predictions, paths = {}, {}
    for key, rule in rules.items():
        predictions[key], observed = simulate(initial, schedule, rule, observed=d)
        if "observed" not in paths:
            paths["observed"] = observed
        paths[key] = simulate(initial, schedule, rule)[1]
    for data in (predictions, paths):
        np.testing.assert_array_equal(data["shared"][:, :CYCLE], data["frozen"][:, :CYCLE])
    fits = [dict(model=k, **asdict(rule), probe_rmse=rmse(probe_errors(rule, probes)))
            for k, rule in rules.items()]
    # Match each learning rule to its own prior, without another fit.
    # This isolates the value of a history conditional on the other coefficients.
    ablations = []
    for key in ("shared", "zero", "opinion_only", "trust_only", "separate"):
        rule = replace(rules[key], alpha_mu=0.)
        frozen, _ = simulate(initial, schedule, rule, observed=d)
        np.testing.assert_array_equal(predictions[key][:, :CYCLE], frozen[:, :CYCLE])
        if key == "shared":
            np.testing.assert_array_equal(predictions["frozen"], frozen)
        for row in score({"adaptive": predictions[key], "frozen": frozen}, d):
            if row["sample"] in ("repeat", "repeat_opposed", "second_other_issue"):
                ablations.append(dict(model=key, **row))
    return {"fits": fits, "scores": list(score(predictions, d)),
            "ablations": ablations, **outcomes(paths)}


def check_csv(path, rows):
    with path.open() as f:
        old = list(csv.DictReader(f))
    assert len(old) == len(rows), path
    for saved, current in zip(old, rows):
        assert saved.keys() == current.keys()
        for key, value in current.items():
            if isinstance(value, (np.floating, float)):
                np.testing.assert_allclose(float(saved[key]), value, atol=.0002,
                                           err_msg=f"{path.name} {key}")
            else:
                assert saved[key] == ("" if value is None else str(value)), (path, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, help="Read original archive instead of data/")
    parser.add_argument("--check", action="store_true", help="Verify all outputs without writing")
    args = parser.parse_args()
    inputs = subset(args.analysis) if args.analysis else load_inputs()
    results = analyze(inputs)
    if not args.check:
        RESULTS.mkdir(exist_ok=True)
    for name, rows in results.items():
        path = RESULTS / f"{name}.csv"
        if args.check:
            check_csv(path, rows)
        else:
            rounded = [{k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()} for row in rows]
            path.write_bytes(table(rounded, tuple(rows[0])))
    print("Verified" if args.check else "Generated", "the scalar fits, scores and autonomous paths.")
    for row in results["scores"][:8]:
        print(row["sample"], row["n"], "shared", round(row["shared"], 3),
              "frozen", round(row["frozen"], 3))


if __name__ == "__main__":
    main()
