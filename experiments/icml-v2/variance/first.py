"""Moments of raw distrust after one exchange between previously untouched agents."""
import argparse
import csv
import io
from math import asin, pi, sqrt

from sweep import HAT, HERE, LUNA, PAPER, np
from scipy.special import ndtr, roots_hermitenorm, roots_legendre


def moments(a, sd, order):
    nodes, wh = roots_hermitenorm(order)
    unit, wu = roots_legendre(order)
    weight = wh[:,None] * wu[None,:] / (2*sqrt(2*pi))
    h = nodes[:,None] / sqrt(2) + a
    mu = sqrt(3)*sd*unit[None,:]
    k = mu / sqrt(2)
    z = ndtr(h)*ndtr(-k) + ndtr(-h)*ndtr(k)
    new = mu + (1-2*ndtr(h))*np.exp(-k*k/2)/(2*sqrt(pi)*z)
    mean = np.sum(weight*new)
    spread = np.sqrt(np.sum(weight*(new-mean)**2))
    return mean, spread


def table():
    output = io.StringIO()
    w = csv.writer(output,lineterminator="\n")
    w.writerow(["a_mu","sd_before","mean_after","sd_after"])
    for a in (0.,.30,HAT):
        for sd in (0.,LUNA,PAPER):
            mean,sigma = moments(a,sd,128)
            np.testing.assert_allclose([mean,sigma], moments(a,sd,64), atol=1e-10,rtol=0.)
            if sd==0:
                expected = (1-2*ndtr(a/sqrt(1.5)))/sqrt(pi)
                assert abs(mean-expected)<1e-12
                if a==0:
                    assert abs(sigma**2 - 2*asin(1/3)/pi**2)<1e-12
            w.writerow([a,sd,round(float(mean),10) if abs(mean)>1e-12 else 0.,
                        round(float(sigma),10)])
    return output.getvalue()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    text=table()
    path=HERE/"first.csv"
    if args.check:
        assert path.read_text()==text
    else:
        path.write_text(text)
    print(text)
