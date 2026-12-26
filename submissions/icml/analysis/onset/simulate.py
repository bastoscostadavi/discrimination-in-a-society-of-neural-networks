"""Full model cross-checks at b=0. Reuses the paper's C++ kernel, built in a temporary directory."""
from pathlib import Path
import os, sys, csv, json, tempfile, subprocess
from concurrent.futures import ThreadPoolExecutor
for name in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.special import ndtr
here=Path(__file__).resolve().parent
phase=here.parent/'phase'
sys.path.insert(0,str(phase))
import dynamics
from ednna.society import SocietyBatch
def simulate(case):
    n,p,t,seed,a,*extra=case
    s=SocietyBatch(n,30,p,f_d=1.,seed=seed)
    Q=np.linalg.svd(s.X[:,0],full_matrices=False)[2].T
    w=np.ascontiguousarray(s.w[:,0]@Q)
    residual=s.w[:,0]-w@Q.T
    C=np.ascontiguousarray(np.tile(np.eye(p),(n,1,1)))
    mu=s.mu[:,:,0].copy()
    V=s.V[:,:,0].copy()
    X=np.ascontiguousarray(s.X[:,0]@Q)
    D=np.full((n,n),float(a))
    counts=np.zeros(3,dtype=np.int64)
    steps=t*n*(n-1)
    rr=s.rng.integers(n,size=steps)
    ee=s.rng.integers(n-1,size=steps)
    ee+=ee>=rr
    pp=s.rng.integers(p,size=steps)
    start=0
    results=[]
    for horizon in (5,10,50,t):
        stop=horizon*n*(n-1)
        fun=channels if extra else dynamics.kernel()
        fun(n,p,p,stop-start,w,C,mu,V,X,D,rr[start:stop],ee[start:stop],pp[start:stop],s.z_floor,s.v_floor,counts,*extra)
        start=stop
        votes=2*(w@X.T>=0).astype(float)-1
        margins=abs(votes.mean(axis=0))
        maj=.5+.5*margins
        eta=1-2*ndtr(mu/np.sqrt(1+V))
        np.fill_diagonal(eta,0.)
        trust=eta.sum()/(n*(n-1))
        if not extra and seed==2026121700 and n==40 and p==5 and horizon==t:
            np.savez(here/('unbiased.npz' if a==0 else 'calibrated.npz'),w=w@Q.T+residual,eta=eta,votes=votes,a=a,seed=seed)
        results.append([n,p,seed,a,horizon,maj.mean(),maj.min(),trust,int(maj.min()>=.9),*counts,*extra])
    return results
def main():
    hat=json.loads((here.parent/'agreeableness/fits.json').read_text())['a_only']['params']['a_nolabels']
    grid=(0.,.1,.15,.2,.25,.30,.35,.40,.45,.5,.6,.8)
    options={'sizes':[(n,5,500,2026122100+i,a) for n in (20,80) for i in range(40) for a in grid],
          'matched':[(40,5,500,2026121700+i,a) for i in range(40) for a in (0.,hat)]}
    options['issues']=[(40,p,500,2026122200+i,a) for p in (1,3,10) for i in range(24) for a in (0.,.10,.15,.2,.25,.3,.35,.4,.5,.6,.7,.8,1.)]
    # Additional full-model check on new agendas. Same a grid in a*sqrt(P) units.
    options['test']=[(40,p,500,2026122300+i,float(z/np.sqrt(p))) for p in (2,4,8) for i in range(40)
                     for z in (.35,.45,.55,.65,.75,.790366122,.85,.95,1.05)]
    options['single']=[(40,1,500,2026121700+i,hat) for i in range(40)]
    options['channels']=[(40,5,500,2026121700+i,at,aw) for i in range(40)
                         for a in (.1,.2,.25,.30,.35,.4,.5,.6,hat)
                         for at,aw in ((a,0.),(0.,a),(a,a))]+[(40,5,500,2026121700+i,0.,0.) for i in range(40)]
    todo=sys.argv[1:] or list(options)
    with tempfile.TemporaryDirectory() as temp:
        dynamics.ROOT=Path(temp)
        subprocess.run(['c++','-O3','-shared','-fPIC','-o',str(dynamics.ROOT/'kernel.so'),str(phase/'kernel.cpp')],check=True)
        if 'channels' in todo:
            global channels
            import ctypes
            so=Path(temp)/'channels.so'
            subprocess.run(['c++','-O3','-shared','-fPIC','-o',str(so),str(here/'channels.cpp')],check=True)
            channels=ctypes.CDLL(str(so)).evolve
            channels.argtypes=list(dynamics.kernel().argtypes)+[ctypes.c_double]
            channels.restype=None
        dynamics.kernel()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for label in todo:
                target=here/(label+'.csv')
                part=target.with_suffix('.part')
                with part.open('w') as f:
                    out=csv.writer(f,lineterminator='\n')
                    out.writerow('N P seed a time mean_majority min_majority mean_trust consensus psd_clips z_floor v_floor'.split()+(['a_opinion'] if label=='channels' else []))
                    for idx,rs in enumerate(pool.map(simulate,options[label])):
                        out.writerows(rs)
                        if (idx+1)%60==0:
                            print(label,idx+1,flush=True)
                            f.flush()
                part.replace(target)
if __name__=='__main__': main()
