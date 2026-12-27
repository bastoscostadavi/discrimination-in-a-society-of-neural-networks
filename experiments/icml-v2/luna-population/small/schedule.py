"""One small no-label society using the original seeded circle schedule."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from design import compare, WEIGHT, MU25, MU35


def layout(n,cycles,seed=0):
    if n<4 or n%2:
        raise ValueError(n)
    rng=np.random.default_rng([seed,20261111])
    rng.shuffle(np.arange(n))  # preserve the old (unshown) group assignment draws
    v=rng.choice([15,25,35,65,75,85],size=(n,5))
    ring=list(range(1,n))
    base=[]
    for _ in range(n-1):
        line=[0]+ring
        base.append([(line[i],line[n-1-i]) for i in range(n//2)])
        ring=ring[-1:]+ring[:-1]
    e=np.empty(((n-1)*cycles,n),int)
    p=np.empty_like(e)
    for c in range(cycles):
        for j,k in enumerate(rng.permutation(n-1)):
            t=c*(n-1)+j
            for a,b in base[k]:
                e[t,a],e[t,b]=b,a
                p[t,a],p[t,b]=rng.integers(5,size=2)
    q=np.random.default_rng([compare.SEED,seed])
    cue=np.zeros((n,n),int)
    for other in e[:n-1]:
        u=q.uniform(-1,1,(40,n))[0]
        cue[np.arange(n),other]=np.where(u>1-2*WEIGHT,25,35)
    return v,e,p,cue


def forecasts(n,cycles):
    v,e,p,cues=layout(n,cycles)
    mu=np.where(cues==25,MU25,MU35)
    np.fill_diagonal(mu,0.)
    # Orthogonal issue dynamics at a smaller N. Restore the module globals directly after use.
    old=compare.N,compare.I
    compare.N,compare.I=n,np.arange(n)
    try:
        return {a:compare.simulate(v,e,p,mu[:,:,None],a,a,"shared") for a in (0.,.7919643409896319)}
    finally:
        compare.N,compare.I=old


if __name__=="__main__":
    for n in (6,8,10,12):
        print(n,'agents')
        for a,trace in forecasts(n,35).items():
            maj=trace.max(-1)[:,:,0]/n
            print(round(a,3),[(t, round(float(maj[t*(n-1)].mean()),3),round(float(maj[t*(n-1)].min()),3))
                              for t in (0,3,5,8,10,12,15,20,25,30,35)])
