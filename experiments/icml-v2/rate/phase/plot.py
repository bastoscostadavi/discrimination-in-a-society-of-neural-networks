"""Plot consensus probability and polarization diagnostics from phase.csv."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "phase.csv").open() as f:
        rows = list(csv.DictReader(f))
    trust = sorted({float(r["mean_initial_trust"]) for r in rows})
    shifts = sorted({float(r["shared_shift_a"]) for r in rows})
    nseeds = int(rows[0]["seeds"])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    fig.suptitle("Two routes to consensus in the Bayesian model", fontsize=15, weight="bold")
    for col, time in enumerate((10, 500)):
        subset = [r for r in rows if int(r["exchanges_per_directed_pair"]) == time]
        def matrix(field):
            return np.array([[float(next(r[field] for r in subset
                                         if float(r["mean_initial_trust"]) == x
                                         and float(r["shared_shift_a"]) == a))
                              for x in trust] for a in shifts])
        ax = axes[0, col]
        im = ax.pcolormesh(edges(trust), edges(shifts), matrix("consensus_fraction"),
                           vmin=0, vmax=1, cmap="viridis", shading="flat")
        ax.contour(trust, shifts, matrix("consensus_fraction"), levels=[.5], colors="white", linewidths=1.5)
        ax.set(title=f"Consensus after {time} exchanges per directed pair",
               xlabel="Mean initial trust  m", ylabel="Shared shift  a")
        ax.set_xlim(-.025,.825)
        fig.colorbar(im, ax=ax, label="Fraction meeting 90% agreement on all five issues")
        ax = axes[1, col]
        im2 = ax.pcolormesh(edges(trust), edges(shifts), matrix("exact_two_camp_count")/nseeds,
                            vmin=0, vmax=1, cmap="magma", shading="flat")
        ax.set(title=f"Two opposing camps after {time} exchanges per pair",
               xlabel="Mean initial trust  m", ylabel="Shared shift  a")
        ax.set_xlim(-.025,.825)
        fig.colorbar(im2, ax=ax, label="Fraction with two opposite vote patterns")
    fig.savefig(HERE / "phase.png", dpi=180)
    fig.savefig(HERE / "phase.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def edges(values):
    values = np.asarray(values)
    mid = (values[1:] + values[:-1]) / 2
    return np.concatenate(([values[0]-(mid[0]-values[0])], mid,
                           [values[-1]+(values[-1]-mid[-1])]))


if __name__ == "__main__":
    main()
