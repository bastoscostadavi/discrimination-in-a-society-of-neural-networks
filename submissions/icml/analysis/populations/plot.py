"""Render both population panels and verify the agreement statistics."""
from pathlib import Path
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
N = 40
CYCLE = N - 1
ISSUES = ["garden", "trains", "notebooks", "museums", "meetings"]
MODELS = {"haiku": 5, "luna": 10}
BLUE = "#135F9B"
ORANGE = "#B74F0B"
INK = "#172F43"


def read_counts():
    """Read strict support and opposition. Neutral answers stay in N."""
    with (HERE / "counts.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    for name, ncycles in MODELS.items():
        groups = []
        for seed in range(5):
            subset = [r for r in rows if (r["model"], int(r["seed"])) == (name, seed)]
            assert [int(r["round"]) for r in subset] == list(range(ncycles * CYCLE + 1))
            groups.append([[[int(r[p + side]) for p in ISSUES]
                            for side in ("_for", "_against")] for r in subset])
        counts = np.array(groups)  # seed, round, side, issue
        assert np.all(counts >= 0) and np.all(counts.sum(axis=2) <= N)
        data[name] = counts
    assert np.array_equal(data["haiku"][:, 0], data["luna"][:, 0])
    return data


def summarize(data):
    values = {}
    for model, ncycles in MODELS.items():
        majority = data[model].max(axis=2) / N
        values[model] = majority.mean(axis=2)
        hits = (majority >= .9).all(axis=2)
        first = [int(np.flatnonzero(h)[0]) if h.any() else None for h in hits]
        sustained = [int(np.flatnonzero(~h)[-1]+1) if h[-1] else None for h in hits]
        assert first == ([24, 31, 50, 31, 35] if model == "haiku" else [None] * 5)
        print(model, "first consensus rounds", first, "through endpoint", sustained)
        cycles = sorted({0, 1, 5, ncycles})
        points = values[model][:, np.array(cycles)*CYCLE].mean(axis=0)
        print(model, "cycles", cycles, "mean majority (%)", (points*100).round(1))
        expected = ([.571, .971, .997] if model == "haiku" else [.571, .670, .863, .894])
        np.testing.assert_allclose(points, expected)
    meetings = data["haiku"][:, :, :, ISSUES.index("meetings")]
    assert meetings[:, -1, 0].tolist() == [40, 40, 0, 40, 40]
    assert meetings[:, -1, 1].tolist() == [0, 0, 40, 0, 0]
    print("Haiku meetings, counts in favor at start and end", meetings[:, [0, -1], 0].tolist())
    return values, meetings[:, :, 0] / N


def render(values, standing):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "xtick.color": "#3A5060", "ytick.color": "#3A5060",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8D9FAB", "axes.linewidth": .6,
        "pdf.fonttype": 42, "pdf.compression": 9
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.75, 2.4), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.066, right=.983, wspace=.25, top=.84, bottom=.22)
    for ax in (left, right):
        ax.tick_params(axis="both", direction="out", length=2.4, width=.6, pad=3)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Interaction cycles", labelpad=4)
        ax.grid(axis="y", color="#DFE5E9", linewidth=.6)
    left.set_title("(a)   Mean majority share", loc="left", pad=9)
    for model, color in [("haiku", BLUE), ("luna", ORANGE)]:
        runs = values[model]
        x = np.arange(runs.shape[1]) / CYCLE
        y = runs.mean(axis=0)
        left.fill_between(x, runs.min(axis=0), runs.max(axis=0),
                          color=color, alpha=.15, linewidth=0)
        left.plot(x, y, lw=1.6, color=color)
        left.plot(x[-1], y[-1], "o", markersize=3.8, color=color, clip_on=False)
    left.text(5.35, .997, f"Haiku  {values['haiku'][:, -1].mean():.1%}", color=BLUE, va="center", weight="bold")
    left.text(10, .752, f"Luna  {values['luna'][:, -1].mean():.1%}", color=ORANGE, ha="right", va="center", weight="bold")
    left.annotate('57.1%', (0, .571), (1.95, .55), color=INK, va='center',
                  arrowprops={'arrowstyle': '-', 'color': INK, 'lw': .65})
    left.plot(0, .571, "o", color=INK, markersize=3, clip_on=False)
    left.set(xticks=np.arange(0, 11, 2), xlim=(0, 10),
             yticks=np.arange(.5, 1.01, .1), ylim=(.48, 1.036))
    right.set_title("(b)   Support for standing meetings", loc="left", pad=9)
    shades = ["#3B83B4", "#468CAF", "#182E4B", "#165990", "#72A8CC"]
    for i, y in enumerate(standing):
        x = np.arange(len(y)) / CYCLE
        right.plot(x, y, lw=1.15 if i != 2 else 1.4, color=shades[i])
    for y, color in [(0, INK), (1, BLUE)]:
        right.plot(5, y, "o", color=color, markersize=3.8, clip_on=False)
    right.text(4.96, .852, "4 Haiku societies in favor", color=BLUE, ha="right", va="center", fontsize=8, weight="bold")
    right.text(4.96, .149, "1 Haiku society against", color=INK, ha="right", va="center", fontsize=8, weight="bold")
    right.set(xticks=np.arange(0, 6), xlim=(0, 5),
              yticks=np.arange(0, 1.01, .25), ylim=(-.055, 1.055))
    dest = HERE.parents[1] / "figures" / "populations.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, metadata={"CreationDate": None, "Title": "Opinion trajectories in interacting language-model populations"})
    plt.close(fig)


if __name__ == "__main__":
    render(*summarize(read_counts()))
