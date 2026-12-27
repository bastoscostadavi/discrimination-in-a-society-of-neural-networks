"""Check fit tables and compare both C++ paths to independent NumPy replays."""
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from data import HERE, panel, observations
from fit import compile_kernel, Sample, TRAIN, TEST, params, uniforms
from forecast import Layout, fits, load

sys.path.insert(0, str(HERE.parent/"populations"))
import compare


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def reference(data, layout, spec, theta, unit, conditional):
    x,e,p,_=data
    z=layout.z if conditional else None
    e,p=e[0],p[0]
    aw,am,m,r,l=params(spec,theta)
    mu=unit-m
    v=np.ones_like(mu)
    w=np.sqrt(2)*compare.ndtri(x[0]/100)
    c=np.ones_like(w)
    values=[]
    for t,(j,k) in enumerate(zip(e,p)):
        i=np.arange(40)
        g=np.sqrt(1+c[i,k])
        b=np.sqrt(1+v[i,j])
        sign=np.where(w[j,k]>=0,1,-1)
        if conditional:
            sign=np.ones_like(i)
            w[i,k]=z[0,:,t]*g
        h=sign*w[i,k]/g
        q=mu[i,j]/b
        fw,fc=compare.response(h+aw,q)
        fm,fv=compare.response(q,h+am)
        w[i,k]+=r*sign*c[i,k]/g*fw
        c[i,k]+=c[i,k]**2/g**2*fc
        if l:
            mu[i,j]+=l*v[i,j]/b*fm
            v[i,j]+=v[i,j]**2/b**2*fv
        if conditional:
            values.append(100*ndtr(w[i,k]/np.sqrt(1+c[i,k])))
        else:
            values.append(np.maximum((w>0).sum(0),(w<0).sum(0))/40)
    return np.array(values)


def check():
    theta=fits()
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp2:
        kernel,fn=compile_kernel(tmp),load(tmp2)
        for name,expected in [("haiku",(.971,.997)),("luna",(.67,.894))]:
            data=panel(name)
            n=data[1].shape[1]
            _,_,majority=observations(data)
            np.testing.assert_allclose(majority[:,[38,-1]].mean(axis=(0,2)),expected)
            train=Sample(kernel,data,TRAIN,78,uniforms(12))
            test=Sample(kernel,data,TEST,n,uniforms(48,909))
            for rule in ("both","trust","shift","original"):
                v=theta[name,rule]
                record=next(d for d in rows("fit.csv") if (d["model"],d["rule"])==(name,rule))
                np.testing.assert_allclose(np.sqrt(train.loss(rule,v)),float(record["train_rmse"]),atol=1e-6)
                result=next(d for d in rows("test.csv") if
                            (d["model"],d["rule"],d["sample"],d["layout"])==(name,rule,"all","pooled"))
                np.testing.assert_allclose(np.sqrt(test.loss(rule,v)),float(result["rmse"]),atol=1e-6)
            single=Sample(kernel,data,[0],n,uniforms(2))
            layout=Layout(fn,data,0,2)
            for rule in ("both","frozen","opinion","trust_shift"):
                v=theta[name,rule]
                p=single.predict(rule,v)
                ref=np.mean([reference(data,single,rule,v,single.unit[0,:,j],True) for j in range(2)],axis=0)
                np.testing.assert_allclose(p[0].T,ref,atol=1e-9)
                prog=layout.simulate(rule,v,2)
                np.testing.assert_array_equal(prog[0],reference(data,layout,rule,v,layout.unit[0],False))
            v=theta[name,"both"]
            np.testing.assert_array_equal(single.predict("both",v)[...,:39],single.predict("frozen",v)[...,:39])
            np.testing.assert_array_equal(layout.simulate("both",v,2)[:,:39],layout.simulate("frozen",v,2)[:,:39])
            # The original orthogonal model must be recovered by setting lambda to one.
            o=compare.simulate(*[v[0] for v in data[:3]],layout.unit.transpose(1,2,0)-.5,
                               .3,.3,"shared")
            np.testing.assert_array_equal(o[1:].max(-1).transpose(2,0,1)/40,
                                          layout.simulate("both",(.3,.5,1.),2))
            for file,curve in [("rollouts.csv","curves.csv"),("aggregate.csv","aggregate_curves.csv")]:
                for row in rows(file):
                    if row["model"]!=name or row.get("layout","pooled")!="pooled":
                        continue
                    seq=[float(item["mean_majority"]) for item in rows(curve) if
                         item["model"]==name and item["rule"]==row["rule"]]
                    assert len(seq)==n
                    np.testing.assert_allclose([seq[38],seq[-1]],[float(row["mean39"]),float(row["last"])])
            print(name, "checked inputs, conditional fits, forecasts, first-cycle invariance and tables")


if __name__=="__main__":
    check()
