"""Probe whether the direct trajectory fits can improve beyond the original grid."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import tempfile
import numpy as np
from aggregate import A,M,R
from fit import TRAIN, TEST, panel, observations, save
from forecast import Layout, load


def run(fn):
    results=[]
    for name in ("haiku","luna"):
        data=panel(name)
        actual=observations(data)[2].mean(2)
        layouts=[Layout(fn,data,i,256) for i in range(5)]
        def objective(theta,ids=TRAIN,n=12):
            val=np.stack([layouts[i].simulate("both",theta,n).mean((0,2)) for i in ids])
            return 100*abs(val-actual[list(ids)]).mean()
        # Extend one face at a time. The two rate ranges cover the respective grid solutions.
        rates=[r for r in R if (1<=r<=4 if name=="haiku" else .15<=r<=1.25)]
        cells=list(product(A,[4.25,4.5,5.,6.],rates))+list(product([-1.25,-1.5,-1.75,-2.],M,rates))
        with ThreadPoolExecutor(max_workers=2) as pool:
            scored=list(zip(pool.map(objective,cells),cells))
        for label,mask in [("higher_trust",lambda a,m:m>4),("more_negative_shift",lambda a,m:a< -1),
                           ("higher_trust_zero_shift",lambda a,m:m>4 and a==0)]:
            cand=sorted((v,t) for v,t in scored if mask(*t[:2]))[:5]
            err,theta=min((objective(t,TRAIN,96),t) for _,t in cand)
            results.append(dict(model=name,extension=label,a=theta[0],mean_trust=theta[1],
                                rate=theta[2],train_mae_pp=err,test_mae_pp=objective(theta,TEST,256)))
        save("edges.csv",results)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(load(tmp))
