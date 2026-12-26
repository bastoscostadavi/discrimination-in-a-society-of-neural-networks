"""Reproduce the first-exchange predictions without generating or modifying files.

Run with Python 3, NumPy and SciPy. The independent check conditions on the
initial distrust rather than on the opinion and evaluates the original update.
"""
from math import erf, exp, log, pi, sqrt
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase"))
from ednna.modulation import F_w, F_mu


ROOT2 = sqrt(2)
MAX_TRUST = erf(0.5)


def gaussian(x):
    return exp(-x*x/2) / sqrt(2*pi)


def margin_density(x):
    return exp(-x*x) / sqrt(pi)


def integral(fn, lower, upper):
    return quad(fn, lower, upper, epsabs=2e-12, epsrel=2e-12)[0]


def source(a):
    def component(x):
        v = MAX_TRUST * erf((x+a)/ROOT2)
        return margin_density(x) * 0.5 * log((1+v)/(1-v))
    return integral(component, -10, 10)


def slope():
    def component(x):
        v = MAX_TRUST * erf(x/ROOT2)
        return margin_density(x) * 2*MAX_TRUST*gaussian(x)/(1-v*v)
    return integral(component, -10, 10)


def switching(a, sign):
    """Probability of changing sides conditional on initial alignment sign."""
    def coefficient(u):
        z = a + sign*u
        return abs(gaussian(z) + sign*u*erf(z/ROOT2))

    def integrand(u):
        factor = coefficient(u)
        if u >= MAX_TRUST * factor:
            return 0.0
        tail = 0.5 - ndtri((1 + u/factor)/2) / ROOT2
        return 2 * margin_density(u) * tail

    # A necessary condition for a switch is u < m [g(0) + u]. Find the
    # exact cutoff for the strongest possible influence to avoid a kink.
    upper = MAX_TRUST * gaussian(0) / (1-MAX_TRUST)
    cutoff = brentq(lambda u: u - MAX_TRUST*coefficient(u), 0, upper)
    return integral(integrand, 0, cutoff)


def direct_switching(a, sign):
    """Integrate over the distrust prior using the unmodified model code.

    At fixed k the final vote margin increases with the prior margin.
    Its derivative is 1 + F_C/2 >= 1/2 by the Gaussian posterior variance
    identity. The sole root lies within [-1, 1] by the bound in switching().
    For k < 0 only an initial disagreement can reverse, and vice versa.
    """
    def conditional(mu_abs):
        k = sign*mu_abs/ROOT2
        def updated(h):
            return h + F_w(h+a, k)/2
        root = brentq(updated, -1, 1, xtol=2e-14)
        return erf(abs(root))

    return 0.5 * integral(conditional, 0, 1)


def direct_source(a):
    def average(h):
        return -margin_density(h) * integral(
            lambda mu: F_mu(h+a, mu/ROOT2)/(2*ROOT2), -1, 1)
    return integral(average, -10, 10)


def main():
    assert abs(slope()-0.35555152654369054) < 1e-10
    print(f"S'(0) = {slope():.9f}")
    print("     a   P(decrease in mu | disagree)    E[-delta mu]    "
          "P(switch | disagree)   P(switch | agree)    P(agree after)")
    for a in (0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.792, 1., 1.2):
        gain, loss = [switching(a, sign) for sign in (-1, 1)]
        agree = 0.5 + (gain-loss)/2
        assert abs(gain-direct_switching(a, -1)) < 1e-9
        assert abs(loss-direct_switching(a, +1)) < 1e-9
        assert abs(source(a)-direct_source(a)) < 1e-9
        assert abs(erf(a) - (2*ndtr(ROOT2*a)-1)) < 1e-14
        if a == 0:
            assert abs(agree-0.5) < 1e-12
        else:
            assert agree < 0.5 and source(a) > 0
        if a == 0.792:
            assert round(erf(a)*100, 2) == 73.73
            assert round(agree*100, 2) == 49.41
        print(f"{a:6.3f}  {erf(a):27.8f}  {source(a):14.8f}  "
              f"{gain:20.8f}  {loss:18.8f}  {agree:16.8f}")


if __name__ == "__main__":
    main()
