"""Exact finite-population law of the projected, fast-trust model."""
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc
from scipy.stats import binom, hypergeom

@lru_cache(None)
def weights(n, d):
    # Both signs can win. A tie has its own order-statistic rule.
    m=np.arange((n+1)//2)
    mass=2*binom.pmf(m,n,.5)
    k=np.arange(n)
    tie=np.zeros(n+1)
    if n%2==0:
        h=n//2
        tie[:-1]=binom.pmf(h,n,.5)*hypergeom.cdf(d,n-1,k,h-1)
        tie[-1]=binom.pmf(h,n,.5)*int(h<=d)
    return m, mass, tie

def probability(a, p=5, n=40, d=None):
    """Probability of at most d final dissenters, with d=floor(n/10) by default."""
    assert p>0 and n>=2 and np.all(np.asarray(a)>=0)
    d=n//10 if d is None else d
    r=erfc(np.asarray(a)*np.sqrt(p))[...,None]
    m,w,tie=weights(n,d)
    out=(binom.cdf(d,m,r)*w).sum(-1)
    if n%2==0:
        out+=(binom.pmf(np.arange(n+1),n,r)*tie).sum(-1)
    return out

def crossing(frac=.5,p=5,n=40,d=None):
    return brentq(lambda a: probability(a,p,n,d)-frac,0.,5.)

if __name__=='__main__':
    for n in (20,40,80):
        print('N',n,'10,50,90% of societies, P=5:',*(round(crossing(f,n=n),6) for f in (.1,.5,.9)))
    print('N=40', [(p,round(crossing(p=p),4)) for p in (1,2,3,4,5,8,10)])
