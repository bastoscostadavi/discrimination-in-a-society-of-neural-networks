"""Render the ICML trust-transfer comparison at single-column width."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "icml/analysis/onset"))
import numpy as np
from plot import blue, fit_value, frame, muted, orange, plt, probability, root, series, wilson_errors


def main():
    shared, matrix = series(5)
    points = {}
    for archive in ("agendas", "separate"):
        runs = np.genfromtxt(root / (archive + ".csv"), delimiter=",", names=True)
        runs = runs[runs["time"] == 500]
        for shift in np.unique(runs["a"]):
            rows = runs[runs["a"] == shift]
            assert len(rows) == len(np.unique(rows["seed"])) == 40
            points[shift] = rows["consensus"].mean()
    separate = np.array(sorted(points))
    fig, ax = plt.subplots(figsize=(3.35, 1.85))
    fig.subplots_adjust(left=.18, bottom=.23, top=.945, right=.975)
    frame(ax)
    ax.set(xlim=(-.03, 1.41), xticks=np.arange(0, 1.4, .2),
           xlabel=r"Common shift $a$", ylabel="Consensus")
    x = np.linspace(0, 1.4, 701)
    ax.plot(x, probability(x, 5), lw=1.25, c=blue)
    ax.plot(x, probability(x, 1)**5, lw=1.25, c=orange, ls="--")
    for xx, yy, col, marker in [(shared, matrix.mean(axis=1), blue, "o"),
                                 (separate, np.array([points[j] for j in separate]), orange, "s")]:
        ax.errorbar(xx, yy, wilson_errors(yy, 40), fmt=marker, c=col, mec="white",
                    mew=.45, ms=3.7, ecolor=col, elinewidth=.75, capsize=1.25, clip_on=False)
    ax.text(.47, .72, "Shared", color=blue, weight="bold", fontsize=7.8)
    ax.text(.39, .21, "Separate", color=orange, weight="bold", fontsize=7.8)
    ax.axvline(fit_value(), ls=(0, (2.8, 2)), color=muted, lw=.8, zorder=1)
    ax.text(fit_value()-.025, .48, r"$\hat a=0.79$", ha="right", va="center", color=muted)
    fig.savefig(HERE / "transfer.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
