"""Check the fast-trust scalar flow against its predicted limiting camps.

Run with python3 check_flow.py. The only dependencies are NumPy and SciPy.
The integration uses unit mobility. The tests compare final agent signs, not
the full vector model or a finite-time estimate of its consensus probability.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtr


def mills(h):
    return np.exp(-0.5 * h**2) / (np.sqrt(2 * np.pi) * ndtr(h))


def integrate(initial, a, horizon=32.0):
    """Integrate between successive zero crossings and exits from (-a,a)."""
    y, t = initial.copy(), 0.0
    side = np.sign(y)
    rigid = np.abs(y) >= a
    flips = []
    while t < horizon:
        # q excludes the receiver. Fix the trust signs until a boundary event.
        q = ((side > 0).sum() - (side > 0)) / (len(y) - 1)
        plus = np.where(rigid & (side < 0), -1, 1)
        minus = np.where(rigid & (side > 0), -1, 1)

        def drift(_, z):
            return (q * plus * mills(plus * (a + z))
                    - (1 - q) * minus * mills(minus * (a - z)))

        # In each chamber the scalar ODEs are autonomous. A zero can only
        # be reached against the current sign. This also excludes a root
        # at the start of a step when restarting just after a crossing.
        can_flip = (~rigid) & (side * drift(t, 0.0) < 0)

        def distances(z):
            return np.r_[np.where(can_flip, side * z, np.inf),
                         np.where(rigid, np.inf, a - side * z)]

        def boundary(_, z):
            return distances(z).min()

        boundary.terminal, boundary.direction = True, -1
        sol = solve_ivp(drift, (t, horizon), y, method="DOP853", events=boundary,
                        rtol=1e-10, atol=1e-12, max_step=0.5)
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
            y[i] = side[i] * a
            rigid[i] = True
    return np.sign(y), flips


def check(y, a):
    actual, flips = integrate(y, a)
    initial = np.sign(y)
    flexible = np.abs(y) < a
    winner = np.sign(initial.sum())
    tied = winner == 0
    if tied and flexible.any():
        first = np.argmin(np.abs(y))
        assert flips and flips[0][1] == first
        winner = -initial[first]
    expected = np.where(flexible, winner, initial)
    np.testing.assert_array_equal(actual, expected)
    assert len(flips) == (initial != expected).sum()
    return tied, len(flips), flips[-1][0] if flips else 0.0


def main():
    rng = np.random.default_rng(20261221)
    results = []
    for n in (5, 6, 40):
        for p in (1, 5):
            for rep in range(4):
                y = rng.standard_normal(n) / np.sqrt(2 * p)
                # Deliberately include exact ties and minimal odd majorities.
                if rep < 2:
                    y = abs(y) * np.where(rng.permutation(n) < n // 2, -1, 1)
                    if rep:
                        y = -y
                for a in (0.0, 0.18, 0.35, 0.79):
                    results.append(check(y, a))
    # Endpoints are rigid, including when their side loses the initial tie.
    for sign in (-1, 1):
        results.append(check(sign * np.array([-.35, -.02, .11, .31]), .35))
    tied, flips, times = np.array(results).T
    print(f"{len(results)} cases passed, {int(tied.sum())} tied initially, "
          f"{int(tied @ (flips > 0))} ties broken by a crossing, "
          f"{int(flips.sum())} sign changes, latest crossing at {times.max():.6f}")


if __name__ == "__main__":
    main()
