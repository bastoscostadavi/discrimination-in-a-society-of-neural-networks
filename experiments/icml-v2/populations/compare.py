"""Matched autonomous forecasts with the orthogonal-agenda Gaussian dynamics."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
N = 40
CYCLES = {1: 1, 5: 5}
I = np.arange(N)
TOPICS = ("gardens", "trains", "notebooks", "museums", "meetings")
GRID = np.arange(50, 96, 5)/100
ROOT2 = np.sqrt(2.)
ROOT2PI = np.sqrt(2*np.pi)
SEED = 20261221


def design(data, seed, P):
    """Use the original partner schedule, with pilot topic indexed by seed."""
    v, e, p = [data[key][seed].astype(int) for key in ("starts","speaker","issue")]
    if P == 1:
        v, e, p = v[:,seed:seed+1], e[:39], 0*p[:39]
    assert v.shape == (N,P) and (v>0).all() and (v<100).all()
    assert e.shape == p.shape == (39*CYCLES[P],N)
    assert e.min() == 0 and e.max() == N-1 and p.min() == 0 and p.max() == P-1
    assert np.all(e != I) and np.array_equal(np.take_along_axis(e,e,axis=1), np.tile(I,(len(e),1)))
    for cycle in np.split(e,CYCLES[P]):
        assert np.array_equal(np.sort(np.vstack([cycle,I]), axis=0), np.tile(I[:,None], (1,N)))
    return v,e,p


def votes(w):
    """Counts by topic, draw and sign. A neutral voter counts toward neither side."""
    return np.stack([(w > 0).sum(axis=0), (w < 0).sum(axis=0)],axis=-1)


def observed(data, seed, P):
    v,e,p = design(data, seed, P)
    ys = data["after" if P == 5 else "single"][seed].astype(int)
    assert ys.shape == e.shape and ys.min() >= 0 and ys.max() <= 100
    seq = [votes((v-50)[...,None])]
    opposed = toward = switched = ties = 0
    for partner, topic, y in zip(e,p,ys):
        listener, other = v[I,topic], v[partner,topic]
        sign = np.where(other>=50,1,-1)
        mask = (listener-50)*(other-50) < 0
        opposed += mask.sum()
        toward += (mask & ((y-listener)*sign>0)).sum()
        switched += (mask & ((y-50)*sign>0)).sum()
        ties += (mask & (y==50)).sum()
        v[I,topic] = y
        seq.append(votes((v-50)[...,None]))
    trace = np.stack(seq)
    least = trace.max(axis=-1).min(axis=1).ravel()
    first = lambda n: int(np.where(least>=n)[0][0]) if least.max()>=n else ""
    return trace, dict(P=P,seed=seed,issue=TOPICS[seed] if P==1 else "all",
                       opposed=opposed,toward=toward,switched=switched,tied_after=ties,
                       first90=first(36),first100=first(40))


def prior(e, draws, seed):
    """Assign i.i.d. raw distrust in first-contact order, as in the pilot checks."""
    mu = np.zeros((N,N,draws))
    rng = np.random.default_rng([SEED,seed])
    for partner in e[:39]:
        mu[I,partner] = rng.uniform(-1,1,(draws,N)).T
    return mu


def response(h,k):
    ph,pk = ndtr(h), ndtr(k)
    normalizer = ph*(1-pk) + (1-ph)*pk
    assert normalizer.min() > 1e-12
    f = (1-2*pk)*np.exp(-.5*h*h)/(ROOT2PI*normalizer)
    return f,-f*(f+h)


def simulate(v,e,p,initial_mu,aw,am,scope,verify=None):
    """Return topic vote counts from round zero, shape (time, issue, draw, sign)."""
    assert scope in ("shared","separate","frozen")
    P,R = v.shape[1],initial_mu.shape[-1]
    w = np.broadcast_to(ROOT2*ndtri(v[...,None]/100),(N,P,R)).copy()
    C = np.ones_like(w)
    copies = P if scope == "separate" else 1
    mu = np.repeat(initial_mu[:,:,None,:],copies,axis=2)
    V = np.ones_like(mu)
    trace = [votes(w)]
    for t,(partner,topic) in enumerate(zip(e,p)):
        link = (I,partner,topic if copies > 1 else 0)
        # Gather all messages and pre-update states before writing any new state.
        sigma = np.where(w[partner,topic]>=0,1,-1)
        c,b = C[I,topic], V[link]
        gc,gv = np.sqrt(1+c),np.sqrt(1+b)
        z,k = sigma*w[I,topic]/gc,mu[link]/gv
        fw,fc = response(z+aw,k)
        w[I,topic] += sigma*c/gc*fw
        C[I,topic] += c*c/(1+c)*fc
        if scope != "frozen":
            fm,fv = response(k,z+am)
            mu[link] += b/gv*fm
            V[link] += b*b/(1+b)*fv
        if verify:
            verify(t,w,C,mu,V)
        trace.append(votes(w))
    assert C.min() > 0 and V.min() > 0 and np.isfinite(w).all() and np.isfinite(mu).all()
    return np.stack(trace)


def scores(trace,actual):
    """By round and draw. Errors use actual votes only after the forecast."""
    majority = trace.max(axis=-1)/N
    target = actual.max(axis=-1)/N
    side = np.sign(trace[...,0]-trace[...,1])
    true = np.sign(actual[...,0]-actual[...,1])
    return dict(majority=majority.mean(axis=1),
                consensus=(majority.min(axis=1)>=.9),
                majority_error=abs(majority.mean(axis=1)-target.mean(axis=1)),
                pro_error=abs(trace[...,0]-actual[...,0]).mean(axis=1)/N,
                winner_match=((side==true) & (true!=0)).mean(axis=1))


def pack(rows):
    headers = list(rows[0])
    return [headers]+[[f"{r[k]:.9g}" if isinstance(r[k],float)
                                       else str(r[k]) for k in headers] for r in rows]


def compute(data):
    A,k0 = float(data["shift"]), float(data["k0"])
    names = ["fitted"] + [str(int(round(100*x))) for x in GRID]
    q = np.r_[ndtr(-k0),GRID]
    fixed = np.broadcast_to(-ROOT2*ndtri(q),(N,N,len(q))).copy()
    fixed[:,:,0] = ROOT2*k0
    panels,observations,series = [],[],defaultdict(list)
    for P in (1,5):
        for seed in range(5):
            print(f"Replaying P={P}, seed={seed}",flush=True)
            v,e,p = design(data,seed,P)
            obs,record = observed(data,seed,P)
            observations.append(record)
            def add(prior_name,scope,shift,panel):
                key = P,prior_name,scope,shift
                if (prior_name in ("observed","symmetric","fitted")
                    and shift in ("data","both","zero") and scope in ("shared","observed")):
                    series[key].append(panel["majority"].mean(axis=1))
                for cycle in sorted({1,CYCLES[P]}):
                    t=cycle*39
                    panels.append(dict(P=P,seed=seed,prior=prior_name,scope=scope,shift=shift,
                        cycle=cycle,draws=panel["majority"].shape[1],
                        majority=float(panel["majority"][t].mean()),
                        consensus=float(panel["consensus"][t].mean()),
                        majority_mae=float(panel["majority_error"][1:t+1].mean()),
                        pro_mae=float(panel["pro_error"][1:t+1].mean()),
                        side_match=float(panel["winner_match"][t].mean())))
            add("observed","observed","data",scores(obs,obs))
            for ps,mu in [(["symmetric"],prior(e,1000 if P==1 else 200,seed)),(names,fixed)]:
                reference = {}
                scopes = ["shared"] if P==1 else ["shared","separate","frozen"]
                for scope in scopes:
                    shifts = [("zero",0.,0.), ("both",A,A)]
                    if P==5 and scope!="frozen":
                        shifts += [("opinion",A,0.), ("trust",0.,A)]
                    for label,aw,am in shifts:
                        pred = simulate(v,e,p,mu,aw,am,scope)
                        # The first cycle cannot use trust from a previous encounter.
                        if aw not in reference:
                            reference[aw] = pred[:40].copy()
                        np.testing.assert_array_equal(pred[:40],reference[aw])
                        if ps==names and (scope=="frozen" or P==1):
                            assert (pred[:,:,1] == pred[0,:,1]).all()
                        result = scores(pred,obs)
                        for j,name in enumerate(ps):
                            s = {k:val if len(ps)==1 else val[:,j:j+1] for k,val in result.items()}
                            add(name,scope,label,s)
    # Keep paired per-layout endpoints and per-cycle population averages.
    conditions = defaultdict(list)
    for row in panels:
        loc = {k:row[k] for k in ("P","prior","scope","shift","cycle")}
        conditions[tuple(loc.items())].append(row)
    means = []
    for key,rows in conditions.items():
        assert sorted(r["seed"] for r in rows)==list(range(5))
        means.append(dict(dict(key),draws=sum(r["draws"] for r in rows),
            **{k:float(np.mean([r[k] for r in rows])) for k in
               ("majority","consensus","majority_mae","pro_mae","side_match")}))
    curves = []
    for (P,prior_name,scope,label),tr in series.items():
        assert len(tr)==5
        for t,m in enumerate(np.mean(tr,axis=0)):
            curves.append(dict(P=P,prior=prior_name,scope=scope,shift=label,
                               round=t,majority=float(m)))
    return {"observed.csv":observations,"comparison.csv":means,"curves.csv":curves,
            "by_layout.csv":panels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="compare all outputs without writing")
    args=parser.parse_args()
    with np.load(HERE/"observations.npz") as z:
        outputs=compute(dict(z))
    for filename,rows in outputs.items():
        path=HERE/filename
        table=pack(rows)
        if args.check:
            with path.open() as f:
                old=list(csv.reader(f))
            assert old == table, f"Results differ in {filename}"
        else:
            with path.open("w",newline="") as f:
                csv.writer(f,lineterminator="\n").writerows(table)
    print("Checked" if args.check else "Saved", ", ".join(outputs))


if __name__=="__main__":
    main()
