"""Retrospective predictions at second encounters on a different issue."""

import argparse
import csv
import gzip
import io
import json
import sys
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "responses"))
import run as scalar
from extract import table

N = scalar.N
CYCLE = scalar.CYCLE
STEPS = 2 * CYCLE
LUNA = HERE / "data" / "luna_after.csv.gz"
RESULTS = HERE / "results"


def shared_rule(inputs):
    params = json.loads(inputs["reference.json"])["a_only"]["params"]
    a = params.pop("a_nolabels")
    return scalar.Rule(a, a, **params)


def extract_luna(runs, initial, archive):
    """Store only numeric updated views. Verify that the archived schedules coincide."""
    rows, before, signs = [], [], []
    for j in range(5):
        path = runs / f"luna-n40-c5-nolabels-s{j}" / "records.jsonl"
        with path.open() as source:
            records = [json.loads(line) for line in islice(source, STEPS*N)]
        for key, field in (("receiver", "r"), ("speaker", "e"), ("issue", "p")):
            np.testing.assert_array_equal([r[field] for r in records],
                                          archive[key][j, :STEPS].ravel())
        np.testing.assert_array_equal([r["round"] for r in records], np.repeat(np.arange(STEPS), N))
        rows.append([r["view_after"] for r in records])
        before.append([r["view_before"] for r in records])
        signs.append([r["side"] for r in records])
    _, x, s = replay(initial, archive, np.array(rows).reshape(5, STEPS, N))
    np.testing.assert_array_equal(x, np.array(before).reshape(x.shape))
    np.testing.assert_array_equal(s, np.array(signs).reshape(s.shape))
    out = io.StringIO()
    np.savetxt(out, np.array(rows).reshape(-1, N), fmt="%i", delimiter=",")
    return out.getvalue().encode()


def replay(initial, d, after):
    """Recover message side from pre-round votes. Match first and second directed contacts."""
    v = initial.copy()
    current = np.arange(len(v))[:, None]
    issue1 = np.full((len(v), N, N), -1)
    prior1 = np.full_like(issue1, -1)
    rows = []
    before, side = [], []
    assert after.shape == (5, STEPS, N) and np.all((0 <= after) & (after <= 100))
    for r in range(STEPS):
        i, e, p = (d[k][:, r] for k in ("receiver", "speaker", "issue"))
        pair = current, i, e
        s = np.where(v[current, e, p] >= 50, 1, -1)
        x = v[current, i, p]
        u = np.where(s > 0, x, 100-x).astype(int)
        y = np.where(s > 0, after[:, r], 100-after[:, r])
        before.append(x)
        side.append(s)
        if r < CYCLE:
            assert np.all(issue1[pair] == -1)
            issue1[pair], prior1[pair] = p, u
        else:
            a, b = issue1[pair], prior1[pair]
            assert np.all(a >= 0) and np.all(b >= 0)
            changed = a != p
            rows.append(np.column_stack([f[changed] for f in (
                np.broadcast_to(current, i.shape), i, a, b, p, s, u, y)]))
        v[current, i, p] = after[:, r]
    keys = ("seed", "listener", "issue1", "u1", "issue2", "side", "u2", "y2")
    data = dict(zip(keys, np.concatenate(rows).T))
    return data, np.stack(before, axis=1), np.stack(side, axis=1)


def permute_loss(rule, current, target, trust):
    """Per-row MSE averaging exactly over all uniform within-stratum permutations."""
    guessed = rule.predict(current[:, None], trust[None, :])
    loss = (guessed-target[:, None])**2
    avg = loss.mean(axis=1)
    # A sensitivity without self-assignments, defined only in groups of size > 1.
    excluded = (loss.sum(axis=1) - loss.diagonal())/(len(loss)-1) if len(loss)>1 else avg
    return avg, excluded


def shuffle(d, rule, keys):
    groups = defaultdict(list)
    for j, key in enumerate(zip(*keys)):
        groups[key].append(j)
    n = len(d["u2"])
    k = rule.trust(d["u1"], rule.h0)
    mse = np.empty(n)
    swapped = np.empty(n)
    sizes = np.empty(n, int)
    varies = np.empty(n, bool)
    crosses = np.empty(n, bool)
    ids = np.empty(n, int)
    for code, idx in enumerate(groups.values()):
        mse[idx], swapped[idx] = permute_loss(rule, d["u2"][idx], d["y2"][idx], k[idx])
        ids[idx] = code
        sizes[idx] = len(idx)
        varies[idx] = np.ptp(d["u1"][idx]) > 0
        crosses[idx] = np.min(k[idx]) < rule.h0 < np.max(k[idx])
    return mse, swapped, sizes, varies, crosses, ids


def samples(d):
    for seed in ("pooled", *range(5)):
        keep = np.ones(len(d["u2"]), bool) if seed == "pooled" else d["seed"] == seed
        yield seed, "all", keep
        yield seed, "opposed", keep & (d["u2"]<50)


def score(d, rule):
    current, y = d["u2"], d["y2"]
    actual = (rule.predict(current, rule.trust(d["u1"], rule.h0))-y)**2
    frozen = (rule.predict(current, rule.h0)-y)**2
    base = [d["seed"], d["issue2"], d["side"]]
    bins = np.minimum(current//10, 9)
    designs = {"bin10": base + [bins],
               "exact": base + [current],
               "both_issues": base + [bins, d["issue1"]],
               "listener": base + [bins, d["listener"]]}
    for match, keys in designs.items():
        shuffled, swapped, sizes, varies, crosses, ids = shuffle(d, rule, keys)
        for seed, sample, keep in samples(d):
            for pool, mask in [("full", keep), ("overlap", keep & (sizes >= 5) & varies)]:
                errors = dict(actual=actual, frozen=frozen, permuted=shuffled,
                              permuted_no_self=swapped, persistence=(current-y)**2)
                row = dict(match=match, pool=pool, seed=seed, sample=sample, n=int(mask.sum()),
                           cells=len(np.unique(ids[mask])), singletons=int((sizes[mask]==1).sum()),
                           different_u1=int(varies[mask].sum()), both_signs=int(crosses[mask].sum()))
                row.update({k: round(float(np.sqrt(v[mask].mean())), 8) if mask.any() else ""
                            for k, v in errors.items()})
                yield row


def support(model, d, threshold):
    u1, u2 = d["u1"], d["u2"]
    groups = [("below", u1<threshold), ("between", (u1>=threshold) & (u1<50)),
              ("at_least_50", u1>=50)]
    for seed, sample, keep in samples(d):
        for label, group in groups:
            mask = keep & group
            delta = d["y2"][mask] - u2[mask]
            target = mask & (u2==35)
            yield dict(model=model, seed=seed, sample=sample, first_support=label, n=mask.sum(),
                       toward=(delta>0).sum(), away=(delta<0).sum(),
                       mean_u2=round(u2[mask].mean(), 5) if mask.any() else "",
                       mean_move=round(delta.mean(), 5) if mask.any() else "",
                       second35=target.sum(), first15_second35=(target & (u1==15)).sum(),
                       first35_second35=(target & (u1==35)).sum(),
                       first65_second35=(target & (u1==65)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and check without writing")
    parser.add_argument("--luna-runs", type=Path, help="Optional original llm-population/runs path")
    args = parser.parse_args()
    inputs = scalar.load_inputs()
    rule = shared_rule(inputs)
    initial, d = scalar.populations(inputs)
    haiku, x, s = replay(initial, d, d["after"][:, :STEPS])
    np.testing.assert_array_equal(x, d["before"][:, :STEPS])
    np.testing.assert_array_equal(s, d["side"][:, :STEPS])
    if args.luna_runs:
        raw = extract_luna(args.luna_runs, initial, d)
        if args.check:
            assert gzip.decompress(LUNA.read_bytes()) == raw
        else:
            LUNA.parent.mkdir(exist_ok=True)
            LUNA.write_bytes(gzip.compress(raw, mtime=0))
    luna_after = np.loadtxt(LUNA, delimiter=",", dtype=int).reshape(5, STEPS, N)
    luna, _, _ = replay(initial, d, luna_after)
    for key in ("seed", "listener", "issue1", "issue2"):
        np.testing.assert_array_equal(haiku[key], luna[key])
    threshold = 100 * ndtr(-rule.a_mu)
    scores = list(score(haiku, rule))
    counts = list(support("haiku", haiku, threshold)) + list(support("luna", luna, threshold))
    for rows, name in [(scores, "scores"), (counts, "support")]:
        out = table(rows, tuple(rows[0]))
        path = RESULTS / f"{name}.csv"
        if args.check:
            assert path.read_bytes() == out, path
        else:
            RESULTS.mkdir(exist_ok=True)
            path.write_bytes(out)
    for row in scores:
        if row["seed"] == "pooled" and row["match"] == "bin10":
            print(row["pool"], row["sample"], row["n"],
                  "actual", row["actual"], "frozen", row["frozen"], "permuted", row["permuted"])
    for row in counts:
        if row["seed"] == "pooled" and row["sample"] == "opposed":
            print(row["model"], row["first_support"], "n", row["n"], "mean move", row["mean_move"])


if __name__ == "__main__":
    main()
