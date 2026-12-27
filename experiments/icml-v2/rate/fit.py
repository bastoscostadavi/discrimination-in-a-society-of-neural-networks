"""Fit shared shift and mean raw initial trust on unprompted population updates."""
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes as ct
import os
import subprocess
import tempfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri
from data import HERE, observations, panel

TRAIN = (0,1,2)
TEST = (3,4)
BOUNDS = [(-1.5,2.5),(-1.,4.),(0.,4.)]  # a, mean raw trust, lambda
SPECS = ("original", "shift", "trust", "both", "unit_rate", "frozen", "opinion", "trust_shift")
FIXED = {"original":{0:0,1:0},"shift":{1:0},"trust":{0:0},"unit_rate":{2:1}}


def compile_kernel(tmp):
    target = str(HERE / "bayes.cpp")
    out = str(tmp) + "/bayes.so"
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O3","-shared","-fPIC",
                    target,"-o",out], check=True)
    kernel=ct.CDLL(out).replay
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    kernel.argtypes=[ct.c_int]*3+[i,i,d,d]+[ct.c_double]*5+[d]
    kernel.restype=None
    return kernel


def params(spec, theta):
    a,m,rate=theta
    return (0. if spec=="trust_shift" else a, 0. if spec=="opinion" else a,
            m, rate, 0. if spec=="frozen" else rate)


def uniforms(samples, seed=26461):
    """One randomized midpoint permutation per link, shared across model variants."""
    rng=np.random.default_rng(seed)
    return (rng.random((5,40,samples,40)).argsort(2)+.5)*(2/samples)-1


class Sample:
    def __init__(self, kernel, data, seeds, rounds, draws, width=1.):
        self.kernel=kernel
        _,e,p,_=data
        self.rounds=rounds
        self.seeds=list(seeds)
        def select(a, dtype):
            x=a[self.seeds,:rounds].transpose(0,2,1)
            return np.ascontiguousarray(x,dtype=dtype)
        self.e,self.p=select(e,np.int32),select(p,np.int32)
        before,after,_=observations(data)
        self.u,self.y=select(before,float),select(after,float)
        self.z=ndtri(np.clip(self.u/100,.005,.995))
        self.unit=np.ascontiguousarray(draws[self.seeds]*width)
        self.draws=draws.shape[2]

    def predict(self, spec, theta):
        out=np.zeros_like(self.z)
        self.kernel(len(self.seeds)*40,self.rounds,self.draws,self.e,self.p,self.z,
                    self.unit,*params(spec,theta),out)
        return 100*out

    def loss(self, spec, theta):
        return np.mean((self.predict(spec,theta)-self.y)**2)

    def fit(self, spec, fixed=None, starts=None, bounds=BOUNDS):
        fixed={**FIXED.get(spec,{}),**(fixed or {})}
        limits=[(fixed[i],fixed[i]) if i in fixed else b for i,b in enumerate(bounds)]
        if starts is None:
            starts=[[.4,.7,1.1],[.05,2.5,.5],[.7,1.4,.45],[.8,1.5,2.5],
                    [-.4,.5,.25],[.1,3.0,.25],[1.4,1.8,1.],[0.,1.,.35]]
            if spec in ("shift","original"):
                starts=starts[:2]+starts[4:5]
        fits=[minimize(lambda x:self.loss(spec,x), start, method="L-BFGS-B",bounds=limits,
                       options=dict(ftol=2.e-10,gtol=2.e-6,maxiter=150)) for start in starts]
        best=min(fits,key=lambda x:x.fun)
        if not best.success:
            raise RuntimeError(best)
        return best.x,best.fun**.5


def save(file,rows):
    with (HERE/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:(round(float(v),8) if isinstance(v,(float,np.floating)) else v)
                        for k,v in row.items()})


def run(kernel):
    rows, scores = [],[]
    for name in ("haiku","luna"):
        data=panel(name)
        train=Sample(kernel,data,TRAIN,78,uniforms(12))
        test=Sample(kernel,data,TEST,data[1].shape[1],uniforms(48,909))
        with ThreadPoolExecutor(max_workers=3) as pool:
            for spec,(theta,rmse) in zip(SPECS,pool.map(train.fit,SPECS)):
                a,m,r=theta
                rows.append(dict(model=name,rule=spec,a=a,mean_trust=m,rate=r,train_rmse=rmse))
                print(name,spec,theta,rmse,flush=True)
                pred=test.predict(spec,theta)
                for seg,sl in {"first":slice(0,39),"returns":slice(39,None),
                               "future":slice(78,None),"all":slice(None)}.items():
                    for seed,idx in [("pooled",slice(None)),(3,0),(4,1)]:
                        y,u,f=test.y[idx,...,sl],test.u[idx,...,sl],pred[idx,...,sl]
                        scores.append(dict(model=name,rule=spec,sample=seg,layout=seed,
                            n=y.size,rmse=np.mean((f-y)**2)**.5,mae=np.mean(abs(f-y)),
                            persistence=np.mean((u-y)**2)**.5,mean_actual=np.mean(y-u),
                            mean_predicted=np.mean(f-u)))
        save("fit.csv",rows)
        save("test.csv",scores)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(compile_kernel(tmp))
