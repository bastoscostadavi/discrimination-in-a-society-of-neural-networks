"""Check replay invariants. Optionally compare to the original independent simulator."""
import argparse
import csv
import sys

import numpy as np
from scipy.special import ndtri

from archive import OLD, PILOT
from compare import HERE, N, I, ROOT2, design, observed, prior, simulate


def check_counts(data):
    one = [observed(data, s, 1) for s in range(5)]
    assert [row["first90"] for _,row in one] == [12,6,8,8,12]
    assert [row["first100"] for _,row in one] == [12,7,11,9,13]
    assert sum(row["opposed"] for _,row in one) == 730
    assert sum(row["toward"] for _,row in one) == 730
    assert all((tr[13:].max(axis=-1) == N).all() for tr,_ in one)
    five = [observed(data, s, 5)[0] for s in range(5)]
    majorities = np.stack(five).max(axis=-1)[...,0]/N
    np.testing.assert_allclose(majorities.mean(axis=(0,2))[[0,39,195]], [.571,.971,.997])
    assert (majorities[:,39,:].min(axis=-1) >= .9).sum() == 4
    assert (majorities[:,65:] >= .9).all()


def check_decomposition(data):
    """With orthogonal issues and separate trust, reordering other topics has no effect."""
    v,e,p = design(data, 2, 5)
    mu0 = prior(e,3,2)
    a = float(data["shift"])
    # Separate and frozen assessments must be independent across topics.
    for scope in ("separate","frozen"):
        base = simulate(v,e,p,mu0,a,a,scope)
        alt = simulate(v,e,np.where(p==0,0,1),mu0,a,a,scope)
        np.testing.assert_array_equal(base[:,0],alt[:,0])
        if scope == "frozen":
            np.testing.assert_array_equal(base,simulate(v,e,p,mu0,a,0.,scope))
    assert (base != simulate(v,e,p,mu0,a,a,"shared")).any()


def check_dense(data):
    """Compare every field and variance at all 195 rounds to the vector implementation."""
    sys.path.insert(0, str(OLD / "phase"))
    from ednna.society import SocietyBatch
    v,e,p = design(data, 0, 5)
    P, R = 5,3
    mu0 = prior(e,R,0)
    mu0[:,:,0] = ROOT2*float(data["k0"])
    for a in (0., float(data["shift"])):
        model = SocietyBatch(N,P,P,d=np.zeros(R))
        model.D[:] = a
        model.w[:] = ROOT2*ndtri(v[:,None,:]/100)
        model.X[:] = np.eye(P)[:,None,:]
        model.mu[:] = mu0
        recv = np.repeat(I,R)
        runs = np.tile(np.arange(R),N)
        def step(t,w,C,mu,V):
            model._interact_gathered(recv, e[t,recv], runs, model.X[p[t,recv],runs])
            np.testing.assert_allclose(model.w, w.transpose(0,2,1), atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(model.C, C.transpose(0,2,1)[...,None]*np.eye(P),
                                       atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(model.mu,mu[:,:,0],atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(model.V,V[:,:,0],atol=1e-11, rtol=1e-11)
        simulate(v,e,p,mu0,a,a,"shared",verify=step)


def check_pilot(data):
    """Reconstruct every archived one-issue simulation checkpoint."""
    with (PILOT / "schedule.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["rule"]=="bayesian"]
    assert len(rows)==2*2*5*40
    for seed in range(5):
        v,e,p = design(data,seed,1)
        for name,mu0 in (("symmetric",prior(e,1000,seed)),
                         ("fitted",np.full((N,N,1),ROOT2*float(data["k0"])))):
            for a in (0.,float(data["shift"])):
                tr = simulate(v,e,p,mu0,a,a,"shared")[:,0]
                m = tr.max(axis=-1)/N
                subset = [r for r in rows if (int(r["seed"]),r["prior"],float(r["a"]))
                          == (seed,name,a)]
                assert [int(r["updates_per_agent"]) for r in subset]==list(range(40))
                for col,x in (("mean_majority",m), ("p_consensus",m>=.9),
                              ("mean_pro",tr[...,0]), ("mean_con",tr[...,1])):
                    np.testing.assert_allclose([float(r[col]) for r in subset],
                                               x.mean(axis=-1),atol=1e-12,rtol=0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",action="store_true",help="also check dense updates and pilot tables")
    args = parser.parse_args()
    with np.load(HERE / "observations.npz") as z:
        data = dict(z)
    check_counts(data)
    check_decomposition(data)
    print("Checked archived counts and intervention invariants.")
    if args.original:
        check_dense(data)
        check_pilot(data)
        print("Checked all 800 pilot rows and 390 dense simulation steps on three states.")
