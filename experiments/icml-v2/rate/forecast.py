"""Run unprompted societies from their initial state, without later LLM inputs."""
import ctypes as ct
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

from fit import TEST, HERE, SPECS, compile_kernel, observations, panel, params, save, ndtri, np


def load(tmp):
    compile_kernel(tmp)
    fn=ct.CDLL(str(Path(tmp)/"bayes.so")).forecast
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_int]*2+[i,i,d,d]+[ct.c_double]*5+[i]
    fn.restype=ct.c_int
    return fn


def fits():
    with (HERE/"fit.csv").open() as f:
        return {(r["model"],r["rule"]):tuple(float(r[k]) for k in ("a","mean_trust","rate"))
                for r in csv.DictReader(f)}


class Layout:
    def __init__(self,fn,data,seed,draws):
        x,e,p,_=data
        self.fn=fn
        self.x=np.sqrt(2)*ndtri(x[seed]/100)
        self.e,self.p=e[seed].astype(np.int32),p[seed].astype(np.int32)
        self.unit=np.random.default_rng([1712026,seed]).uniform(-1,1,(draws,40,40))

    def simulate(self,spec,theta,draws):
        assert draws<=len(self.unit)
        t=len(self.e)
        out=np.empty((draws,t,5),np.int32)
        status=self.fn(t,draws,self.e,self.p,self.x,self.unit,*params(spec,theta),out)
        if status:
            raise FloatingPointError((status,spec,theta))
        return out/40


def run(fn):
    fit=fits()
    table,series,grid=[],[],[]
    for name in ("haiku","luna"):
        data=panel(name)
        obs=observations(data)[2][list(TEST)]
        runs=[Layout(fn,data,s,256) for s in TEST]
        def simulations(spec,theta,draws):
            return np.stack([r.simulate(spec,theta,draws) for r in runs])
        for spec in ("observed",)+SPECS+("remove_shift","remove_trust"):
            if spec=="observed":
                pred=obs[:,None]
            elif spec.startswith("remove"):
                a,m,r=fit[name,"both"]
                pred=simulations("both",(0 if spec=="remove_shift" else a,
                                         0 if spec=="remove_trust" else m,r),256)
            else:
                pred=simulations(spec,fit[name,spec],256)
            traj=pred.mean(axis=3)
            consensus=(pred.min(axis=3)>=.9)
            for seed,idx in [("pooled",slice(None)),(3,slice(0,1)),(4,slice(1,2))]:
                yhat=traj[idx].mean(axis=1)
                y=obs[idx].mean(axis=2)
                table.append(dict(model=name,rule=spec,layout=seed,
                    mean39=yhat[:,38].mean(),last=yhat[:,-1].mean(),
                    consensus39=consensus[idx,:,38].mean(),consensus_last=consensus[idx,:,-1].mean(),
                    trajectory_mae_pp=100*abs(yhat-y).mean(),
                    issue_mae_pp=100*abs(pred[idx].mean(axis=1)-obs[idx]).mean(),
                    draw_mae_pp=100*abs(traj[idx]-y[:,None]).mean()))
            for t,val in enumerate(traj.mean(axis=(0,1))):
                series.append(dict(model=name,rule=spec,round=t+1,mean_majority=val))
        save("rollouts.csv",table)
        save("curves.csv",series)
        rate=fit[name,"both"][2]
        def cell(am):
            a,m=am
            pred=simulations("both",(a,m,rate),24)
            return dict(model=name,a=a,mean_trust=m,rate=rate,draws=48,
                        consensus=(pred[:,:,-1].min(axis=2)>=.9).mean(),
                        majority=pred[:,:,-1].mean(),
                        trajectory_mae_pp=100*abs(pred.mean(axis=(1,3))-obs.mean(axis=2)).mean())
        cells=[(a,m) for a in np.arange(-.3,1.51,.1) for m in np.arange(0,3.51,.125)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            grid.extend(pool.map(cell,cells))
        save("matched.csv",grid)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(load(tmp))
