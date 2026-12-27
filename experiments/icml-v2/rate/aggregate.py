"""Fit agreement trajectories directly and compare with the individual-update fit."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import tempfile

from fit import TRAIN, TEST, np, panel, observations, save
from forecast import Layout, load

A = [-1.,-.75,-.5,-.25,0.,.125,.25,.375,.5,.625,.75,.875,1.,1.25,1.5]
M = np.arange(0.,4.01,.25)
R = [.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.8,1.,1.25,1.5,1.75,2.,2.25,2.5,3.,3.5,4.]


def run(fn):
    profiles, summary, curves=[],[],[]
    for name in ("haiku","luna"):
        data=panel(name)
        obs=observations(data)[2]
        layouts=[Layout(fn,data,s,256) for s in range(5)]
        def score(theta,seeds,draws):
            pred=np.stack([layouts[s].simulate("both",theta,draws) for s in seeds])
            trajectory=pred.mean(axis=(1,3))
            difference=abs(trajectory-obs[list(seeds)].mean(axis=2))
            return 100*difference.mean(), trajectory.mean(axis=0), (pred[:,:,-1].min(axis=2)>=.9).mean()
        def train(theta):
            err,_,_=score(theta,TRAIN,12)
            return err,theta
        with ThreadPoolExecutor(max_workers=3) as pool:
            cells=list(pool.map(train,product(A,M,R)))
        # Average over more priors for the best grid choices under each constraint.
        for a,m in product(A,M):
            err,(_,_,r)=min(x for x in cells if x[1][:2]==(a,m))
            profiles.append(dict(model=name,a=a,mean_trust=m,rate=r,mae_pp=err))
        for rule,allow in [("original",lambda a,m:a==0 and m==0),
                           ("shift",lambda a,m:m==0),("trust",lambda a,m:a==0),
                           ("both",lambda a,m:True)]:
            subset=sorted(x for x in cells if allow(*x[1][:2]))
            best5=[x[1] for x in subset[:5]]
            err,theta=min((score(th,TRAIN,96)[0],th) for th in best5)
            close=[th for v,th in subset if v<=subset[0][0]+.5]
            ev,path,prob=score(theta,TEST,256)
            a,m,r=theta
            summary.append(dict(model=name,rule=rule,a=a,mean_trust=m,rate=r,
                                train_mae_pp=err,test_mae_pp=ev,mean39=path[38],last=path[-1],
                                consensus_last=prob,within_half_point=len(close),
                                min_a=min(t[0] for t in close),max_a=max(t[0] for t in close),
                                min_m=min(t[1] for t in close),max_m=max(t[1] for t in close)))
            for t,val in enumerate(path):
                curves.append(dict(model=name,rule=rule,round=t+1,mean_majority=val))
        save("aggregate.csv",summary)
        save("profile.csv",profiles)
        save("aggregate_curves.csv",curves)
        print(summary[-2:],flush=True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(load(tmp))
