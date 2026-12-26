"""Summarize packed full-vector votes. Each independent unit is a matched seed."""
import argparse
import csv
import io

from simulate import (HERE, HAT, N, OPINION, TRUST, TIMES, LONG_OPINION, LONG_TRUST,
                      LONG_TIMES, SEEDS, np, read_votes)


def metrics(votes):
    positive = votes.sum(axis=-2, dtype=int)
    majority = np.maximum(positive, N-positive) / N
    return (majority.min(axis=-1) >= .9, majority.mean(axis=-1),
            majority.min(axis=-1), np.sign(2*positive - N))


def cells(votes, opinion, trust, times):
    ok, mean, weakest, wins = metrics(votes)
    for k, t in enumerate(times):
        for i, aw in enumerate(opinion):
            for j, am in enumerate(trust):
                reverse = wins[:, i, j, k] * wins[:, 0, j, k] < 0
                yield dict(time=t, a_w=aw, a_mu=am, seeds=len(SEEDS),
                           consensus=ok[:, i, j, k].sum(),
                           unanimous=(weakest[:, i, j, k] == 1.).sum(),
                           mean_majority=round(mean[:, i, j, k].mean(), 8),
                           issues_reversed_vs_aw0=reverse.sum(),
                           seeds_with_reversal=reverse.any(axis=-1).sum())


def contrasts(votes, opinion, trust, times):
    """Percentile intervals for differences vs zero opinion shift at fixed trust shift."""
    ok, _, _, wins = metrics(votes)
    rng = np.random.default_rng(20261226)
    index = rng.integers(len(SEEDS), size=(10000, len(SEEDS)))
    for k, t in enumerate(times):
        i = list(opinion).index(HAT)
        for am in (.3, HAT):
            j = list(trust).index(am)
            delta = ok[:, i, j, k].astype(int) - ok[:, 0, j, k].astype(int)
            reverse = (wins[:, i, j, k] * wins[:, 0, j, k] < 0).mean(axis=-1)
            for name, x in (("consensus_difference", delta), ("winner_reversals", reverse)):
                lo, hi = np.quantile(x[index].mean(axis=1), [.025, .975])
                yield dict(time=t, a_mu=am, contrast=name, estimate=round(x.mean(), 6),
                           lower=round(lo, 6), upper=round(hi, 6))


def plot(votes):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink = "#142d44"
    cmap = LinearSegmentedColormap.from_list("frequency",
        ["#eff4f7", "#b1d9df", "#5aabbc", "#20688d", "#0d355d"])
    mpl.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans",
                         "font.size":8, "text.color":ink, "axes.labelcolor":ink,
                         "ytick.color":ink, "xtick.color":ink})
    counts = metrics(votes)[0].sum(axis=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.7, 2.26))
    fig.subplots_adjust(left=.095, right=.996, top=.855, bottom=.22, wspace=.136)

    def label(x):
        return "0" if x == 0 else f"{x:.2f}".lstrip("0")

    for ax, t, letter in ((left, 10, "a"), (right, 500, "b")):
        f = counts[:, :, list(TIMES).index(t)]
        ax.imshow(f, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=40,
                  interpolation="none")
        ax.set_xticks(range(len(TRUST)), [label(x) for x in TRUST], fontsize=7.2)
        ax.set_yticks(range(len(OPINION)), [label(x) for x in OPINION], fontsize=7.2)
        ax.tick_params(which="both", length=0, pad=2.5)
        ax.set_xticks(np.arange(.5, len(TRUST)-1), minor=True)
        ax.set_yticks(np.arange(.5, len(OPINION)-1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.65)
        ax.spines[:].set_visible(False)
        for (i,j), value in np.ndenumerate(f):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=7.4,
                    color=("white" if value >= 24 else ink))
        ax.set_xlabel(r"Trust shift $a_\mu$", labelpad=3)
        ax.set_title(f"({letter})   {t} exchanges per ordered pair", loc="left",
                     fontsize=8.5, fontweight="bold", pad=6, color=ink)
    left.set_ylabel(r"Opinion shift $a_w$", labelpad=3)
    fig.savefig(HERE/"channels.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE/"channels.png", dpi=170)
    plt.close(fig)


def save(name, rows, verify):
    rows = list(rows)
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if verify:
        if (HERE/name).read_text() != s.getvalue():
            raise ValueError(f"{name} differs from values in the packed archive")
    else:
        (HERE/name).write_text(s.getvalue())


def check_reference(path, votes):
    ok, mean, weakest, _ = metrics(votes)
    n = 0
    with path.open() as f:
        for row in csv.DictReader(f):
            aw = float(row["a_opinion"])
            if aw not in OPINION:
                continue
            z = (list(SEEDS).index(int(row["seed"])), list(OPINION).index(aw),
                 list(TRUST).index(float(row["a"])), list(TIMES).index(int(row["time"])))
            assert ok[z] == int(row["consensus"])
            assert abs(mean[z] - float(row["mean_majority"])) < 1e-8
            assert abs(weakest[z] - float(row["min_majority"])) < 1e-8
            n += 1
    assert n == 3200
    print(n, "overlapping checkpoints match original consensus and majority summaries.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check tables without writing")
    parser.add_argument("--reference", action="store_true", help="compare with v1 channels.csv")
    args = parser.parse_args()
    v = read_votes()
    extra = read_votes(longer=True)
    np.testing.assert_array_equal(extra[:, :, :, 0],
        v[:, np.isin(OPINION, LONG_OPINION)][:, :, np.isin(TRUST, LONG_TRUST), -1])
    stats = list(cells(v, OPINION, TRUST, TIMES))
    more = list(cells(extra, LONG_OPINION, LONG_TRUST, LONG_TIMES))
    pairs = list(contrasts(v, OPINION, TRUST, TIMES))
    pairs += [row for row in contrasts(extra, LONG_OPINION, LONG_TRUST, LONG_TIMES)
              if row["time"] > TIMES[-1]]
    save("grid.csv", stats, args.check)
    save("continuation.csv", more, args.check)
    save("paired.csv", pairs, args.check)
    if args.reference:
        check_reference(HERE.parents[2]/"submissions/icml/analysis/onset/channels.csv", v)
    if not args.check:
        plot(v)
    for row in more:
        if row["time"] in (500, 5000):
            print(", ".join(f"{key}={val}" for key, val in row.items()))
    print("Fraction of votes differing between continuation and t=500 checkpoints",
          (extra[:, :, :, 1:] != extra[:, :, :, :1]).mean())


if __name__ == "__main__":
    main()
