"""Event-driven numerical test of the two-shift, common-axis prediction.

Extends the original onset/check_flow.py, with independent shifts in the
speaker response and trust boundaries. The integration never uses the
initial majority or the predicted winner.
"""
from pathlib import Path
from argparse import ArgumentParser
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import log_ndtr

HERE = Path(__file__).resolve().parent
AW = (-.6, 0., .35, .79, 1.2)
AM = (0., .18, .35, .79)
LOG_SCALE = .5 * np.log(2 * np.pi)


def mills(x):
    return np.exp(-.5 * np.square(x) - LOG_SCALE - log_ndtr(x))


def integrate(initial, aw, am, horizon=60.):
    """Integrate a chamber at a time, retaining the incoming crossing direction."""
    y, t = initial.copy(), 0.
    side = np.sign(y)
    exterior = np.abs(y) >= am
    flips = []
    while t < horizon:
        q = ((side > 0).sum() - (side > 0)) / (len(y) - 1)
        # Trust sign is frozen inside a chamber. Equality at |y|=am is exterior.
        pos = np.where(exterior & (side < 0), -1, 1)
        neg = np.where(exterior & (side > 0), -1, 1)

        def drift(_, z):
            return (q * pos * mills(pos * (aw + z))
                    - (1 - q) * neg * mills(neg * (aw - z)))

        # Exclude a spurious crossing on restarting at y=0.
        crossing = (~exterior) & (side * drift(t, 0.) < 0)

        def distances(z):
            return np.r_[np.where(crossing, side * z, np.inf),
                         np.where(exterior, np.inf, am - side * z)]

        def boundary(_, z):
            return distances(z).min()

        boundary.terminal, boundary.direction = True, -1
        sol = solve_ivp(drift, (t, horizon), y, method="DOP853", events=boundary,
                        rtol=1e-10, atol=1e-12, max_step=.5)
        if not sol.success or sol.t[-1] <= t:
            raise RuntimeError(f"Integration stalled at {t}: {sol.message}")
        t, y = sol.t[-1], sol.y[:, -1].copy()
        if sol.status == 0:
            break
        event, i = divmod(int(distances(y).argmin()), len(y))
        if event == 0:
            y[i] = 0
            side[i] *= -1
            flips.append((t, i))
        else:
            y[i] = side[i] * am
            exterior[i] = True
    return np.sign(y), flips


def cases():
    """Same starts as the one-shift reference including deliberate ties."""
    rng = np.random.default_rng(20261221)
    for n in (5, 6, 40):
        for p in (1, 5):
            for rep in range(4):
                y = rng.standard_normal(n) / np.sqrt(2 * p)
                if rep < 2:
                    y = abs(y) * np.where(rng.permutation(n) < n // 2, -1, 1)
                    if rep:
                        y = -y
                for am in AM:
                    yield y, am
    for sign in (-1, 1):
        yield sign * np.array([-.35, -.02, .11, .31]), .35


def check(y, aw, am):
    actual, flips = integrate(y, aw, am)
    initial = np.sign(y)
    flexible = np.abs(y) < am
    winner = np.sign(initial.sum())
    tied = winner == 0
    if tied and flexible.any():
        first = np.argmin(np.abs(y))
        assert flips and flips[0][1] == first
        winner = -initial[first]
    expected = np.where(flexible, winner, initial)
    np.testing.assert_array_equal(actual, expected)
    assert len(flips) == (initial != expected).sum()
    return tied, len(flips), flips[-1][0] if flips else 0.


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify saved summary in place")
    args = parser.parse_args()
    rows = []
    for aw in AW:
        data = np.array([check(y, aw, am) for y, am in cases()])
        tied, flips, times = data.T
        rows.append(dict(a_w=aw, cases=len(data), ties=int(tied.sum()),
                         ties_broken=int(tied @ (flips > 0)), switches=int(flips.sum()),
                         last_switch_time=round(times.max(), 8)))
        print(rows[-1], flush=True)
    path = HERE / "flow.csv"
    if args.check:
        with path.open() as f:
            old = list(csv.DictReader(f))
        assert len(rows) == len(old)
        for row, ref in zip(rows, old):
            for k in row:
                np.testing.assert_allclose(row[k], float(ref[k]), rtol=1e-7)
    else:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
