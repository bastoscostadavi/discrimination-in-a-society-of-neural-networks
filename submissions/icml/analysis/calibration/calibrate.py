"""Fit behavioral models to the 252 probes, then evaluate held-out societies."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
PROMPTS = ("nolabels", "labels", "in", "out")
MODELS = ("no_shift", "a_only", "a_b")
BASELINES = ("constant_fraction", "group_fraction")
SCALE = ("alpha_w", "alpha_mu", "h0")
FIELD = tuple("a_" + p for p in PROMPTS) + tuple("b_" + p for p in PROMPTS[1:])
NFIELD = dict(zip(MODELS, (0, 4, 7)))
SQRT_2PI = np.sqrt(2 * np.pi)


def load_probes():
    with (HERE / "probes.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {
        "prompt": np.array([PROMPTS.index(r["prompt"]) for r in rows]),
        **{k: np.array([float(r[k] or np.nan) for r in rows])
           for k in ("relation", "issue", "u", "y", "history1", "history2", "prior_rating", "new_rating")},
    }


def populations():
    """Rows are consecutive rounds, each with one update of every receiver."""
    metadata = json.loads((HERE / "initial.json").read_text())
    rows = {m["population"]: [] for m in metadata}
    with gzip.open(HERE / "societies.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            rows[row["population"]].append(row)
    for m in metadata:
        name = m["population"]
        n = len(m["groups"])
        batch = rows[name]
        data = {k: np.array([PROMPTS.index(r[k]) if k == "prompt" else int(r[k])
                             for r in batch]).reshape(-1, n)
                for k in batch[0] if k != "population"}
        assert np.all(np.sort(data["receiver"], axis=1) == np.arange(n))
        yield name, np.array(m["views"], float), np.array(m["groups"]), data


def probit(u):
    return ndtri(np.clip(u / 100, 0.005, 0.995))


def modulation(x, y):
    """Derivative with respect to the first field. Symmetry gives both signals."""
    a, b = ndtr(x), ndtr(y)
    z = np.maximum(a + b - 2 * a * b, 1e-12)
    return (1 - 2 * b) * np.exp(-x * x / 2) / (SQRT_2PI * z)


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def cell(prompt, relation):
    # 0 for no labels, then same and other for each visible-label prompt.
    return np.where(prompt == 0, 0, 2 * prompt - (relation > 0)).astype(int)


def fit_fraction(d, by_group):
    group = cell(d["prompt"], d["relation"]) if by_group else np.zeros(len(d["u"]), int)
    room, step = 100 - d["u"], d["y"] - d["u"]
    rates = np.bincount(group, room * step) / np.bincount(group, room * room)
    rates = np.clip(rates, 0, 1)
    return dict(rates=rates.tolist(), train_rmse=rmse(step - rates[group] * room))


def fit_model(d, name, starts=30):
    """Bounded nonlinear least squares. No sign restriction on the fields."""
    n = NFIELD[name]
    h, y = probit(d["u"]), d["y"]
    c, relation = d["prompt"], d["relation"]
    design = np.column_stack((np.eye(4)[c], np.eye(4)[c, 1:] * relation[:, None]))[:, :n]
    history = []
    for k in ("history1", "history2"):
        present = np.isfinite(d[k])
        history.append((present, probit(d[k][present])))

    def residual(v):
        aw, am, h0 = v[-3:]
        shift = design @ v[:n]
        latent = np.full(len(h), h0)
        for mask, past in history:
            latent[mask] += am * modulation(latent[mask], past + shift[mask])
        return 100 * ndtr(h + aw * modulation(h + shift, latent)) - y

    lo = [-4] * n + [0, 0, -3]
    hi = [4] * n + [8, 8, 3]
    rng = np.random.default_rng(1)
    best = None
    for i in range(starts):
        fields = [0.] * n if i == 0 else rng.uniform(-2, 2, n).tolist()
        start = fields + rng.uniform(.1, 3, 2).tolist() + [rng.uniform(-2, 1)]
        fit = least_squares(residual, start, bounds=(lo, hi), max_nfev=2000)
        if best is None or fit.cost < best.cost:
            best = fit
    params = dict(zip(FIELD[:n] + SCALE, best.x.tolist()))
    return dict(params=params, train_rmse=rmse(best.fun))


def fit_all(train, starts=30):
    return {
        **{k: fit_model(train, k, starts) for k in MODELS},
        **{k: fit_fraction(train, k == "group_fraction") for k in BASELINES}
    }


def predict(fit, d, views, observed=False):
    """One-step predictions or autonomous rollouts using the same schedule."""
    r, e, p = d["receiver"], d["speaker"], d["issue"]
    if fit and "rates" in fit:
        rates = np.array(fit["rates"])
        weight = rates[0] if rates.size == 1 else rates[cell(d["prompt"], d["relation"])]
        weight = np.broadcast_to(weight, r.shape)
    elif fit:
        par = fit["params"]
        a = np.array([par.get("a_" + c, 0.) for c in PROMPTS])
        b = np.array([par.get("b_" + c, 0.) for c in PROMPTS])
        shift = a[d["prompt"]] + d["relation"] * b[d["prompt"]]
        latent = np.full((len(views), len(views)), par["h0"])
    v = views.copy()
    for j, (i, k, t) in enumerate(zip(r, e, p)):
        side = np.where(v[k, t] >= 50, 1, -1)
        before = v[i, t]
        if observed or fit is None:
            assert np.array_equal(side, d["side"][j])
            assert np.array_equal(before, d["before"][j])
        u = np.where(side > 0, before, 100 - before)
        if fit is None:
            after = d["after"][j]
        else:
            if "rates" in fit:
                y = u + weight[j] * (100 - u)
            else:
                h = probit(u)
                hm, hw = latent[i, k], h + shift[j]
                y = 100 * ndtr(h + par["alpha_w"] * modulation(hw, hm))
                latent[i, k] += par["alpha_mu"] * modulation(hm, hw)
            after = np.where(side > 0, y, 100 - y)
        v[i, t] = d["after"][j] if observed else after
        yield i, k, before, side, after, v


def score(fits, societies, issue=None):
    pooled = {}
    for name, views, _, d in societies:
        keep = d["issue"] == issue if issue is not None else np.ones_like(d["issue"], bool)
        errors = {"persistence": (d["before"] - d["after"])[keep]}
        for key, fit in fits.items():
            preds = np.stack([row[4] for row in predict(fit, d, views, observed=True)])
            errors[key] = (preds - d["after"])[keep]
        pooled[name] = errors
    rows = {}
    for size, prefix in ((10, False), (40, True)):
        subset = [v for key, v in pooled.items() if key.startswith("large") == prefix]
        pooled[f"N{size}"] = {k: np.concatenate([v[k] for v in subset]) for k in subset[0]}
    for key, errors in pooled.items():
        rows[key] = {"n":len(errors["persistence"]), **{k:rmse(e) for k,e in errors.items()}}
    return rows


def rollout(fit, data, views, groups):
    n = len(groups)
    counts = np.zeros((n, n))
    totals = np.zeros_like(counts)
    upper = np.triu_indices(n, 1)
    same = np.outer(groups, groups)[upper]
    for i, k, before, side, after, v in predict(fit, data, views):
        room = np.where(side > 0, 100 - before, before)
        keep = room > 0
        pairs = (i[keep], k[keep])
        counts[pairs] += 1
        totals[pairs] += np.clip((after[keep] - before[keep]) * side[keep] / room[keep], -1, 1)
        eta = np.divide(totals, counts, out=np.full_like(counts, np.nan), where=counts > 0)
        sym = ((eta + eta.T) / 2)[upper]
        majority = np.maximum((v > 50).mean(axis=0), (v < 50).mean(axis=0))
        yield float(majority.mean()), float(np.nanmean(sym)), float(np.nanmean(sym * same))


def save_csv(filename, records):
    with (HERE / filename).open("w") as fh:
        writer = csv.DictWriter(fh, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    probes, societies = load_probes(), list(populations())
    assert len(probes["u"]) == 252 and len(societies) == 10
    fits = fit_all(probes)
    results = score(fits, societies)
    assert results["N10"]["n"] == 1350 and results["N40"]["n"] == 39000
    print(json.dumps(fits, indent=2), flush=True)
    print(json.dumps(results, indent=2), flush=True)
    (HERE / "fits.json").write_text(json.dumps(fits, indent=2) + "\n")
    save_csv("scores.csv", [{"population":p, **s} for p,s in results.items()])
    rows = []
    for population, views, groups, dataset in societies:
        for k, fit in {"observed":None, **fits}.items():
            tr = list(rollout(fit, dataset, views, groups))
            for j, (m, t, r) in enumerate(tr):
                if len(views) == 10 or (j + 1) % (len(views) - 1) == 0:
                    rows.append(dict(population=population, model=k, round=j+1,
                                     majority=m, mean_influence=t, alignment=r))
    save_csv("rollouts.csv", rows)


if __name__ == "__main__":
    main()
