"""Stability of the two-factor one-step fit to window, layout, prior and rate."""
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fit import TRAIN, Sample, compile_kernel, panel, save, uniforms, np
from forecast import fits


def run(kernel):
    results=[]
    reference=fits()
    for name in ("haiku","luna"):
        data=panel(name)
        cases=[("layout_"+str(i),[i],78,12,1.,None) for i in range(5)]
        cases.extend([("first_cycle",TRAIN,39,12,1.,None),
                      ("homogeneous",TRAIN,78,1,0.,None),
                      ("more_draws",TRAIN,78,36,1.,None),
                      ("all_layouts",range(5),78,12,1.,None)])
        cases.extend(("rate_"+str(l),TRAIN,78,12,1.,l) for l in (.25,.5,.75,1.,1.5,2.,2.5,3.,3.5,4.))
        def estimate(args):
            label,seeds,t,n,width,rate=args
            sample=Sample(kernel,data,seeds,t,uniforms(n,375 if n==36 else 26461),width)
            starts=[reference[name,"both"],[.1,3.,.25],[.8,1.4,2.4],[.6,1.6,.43]]
            if rate is not None:
                starts=[reference[name,"both"],[-.2,3.,rate],[1.5,.5,rate]]
            theta,rmse=sample.fit("both",fixed={} if rate is None else {2:rate},starts=starts)
            return dict(model=name,case=label,a=theta[0],mean_trust=theta[1],rate=theta[2],rmse=rmse)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results.extend(pool.map(estimate,cases))
        save("sensitivity.csv",results)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(compile_kernel(tmp))
