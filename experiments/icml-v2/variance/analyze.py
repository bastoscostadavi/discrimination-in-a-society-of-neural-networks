"""Consensus frequencies, paired bootstrap midpoints and checks against the original experiment."""
import argparse
import csv
import io
from math import sqrt

from sweep import (A, HERE, LABELS, LUNA, M25, M35, MEAN, N, P, PAPER, SD,
                   SEEDS, TIMES, W, load, model, np)

I = list(SD).index(LUNA)
J = list(SD).index(PAPER)
BOOT = 10000
PAIRS = [(I,J), (0,J), (len(SD),I), (len(SD)+1,len(SD)), (len(SD)+1,J)]
TWO_SD = sqrt(W*(1-W))*(M25-M35)


def crossing(f, level=.5, x=A):
    """First upward crossing, linear between the sampled points. Missing if unreached."""
    f = np.asarray(f)
    reached = f >= level
    b = np.argmax(reached,axis=-1)
    i = np.maximum(0,b-1)
    before, after = (np.take_along_axis(f,k[...,None],axis=-1)[...,0] for k in (i,b))
    weight = np.divide(level-before,after-before,out=np.zeros_like(before,dtype=float),
                       where=after>before)
    return np.where(reached.any(axis=-1),x[i]+weight*(x[b]-x[i]),np.nan)


def interval(x):
    valid = x[np.isfinite(x)]
    if not len(valid):
        return "", "", 0
    lo,hi = np.quantile(valid,[.025,.975])
    return lo,hi,len(valid)


def wilson(x,n):
    p = x/n
    z = 1.959963984540054
    m = 1+z**2/n
    center = (p+z**2/(2*n))/m
    width = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/m
    return max(0.,center-width),min(1.,center+width)


def table(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (round(float(v),8) if np.isfinite(v) else "")
                         if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
    return f.getvalue()


def camps(votes, trust):
    # Each agent's vote vector must match or exactly invert the first agent's.
    aligned = (votes == votes[...,:1,:])
    common = (aligned.all(axis=-1) | (~aligned).all(axis=-1)).all(axis=-1)
    minority = aligned[...,0].sum(axis=-1)
    minority = np.minimum(minority,N-minority)
    # Use a minority of at least five so the camps are distinct from 90% consensus.
    return common & (minority>4) & (trust[...,1] == N*(N-1))


def reference(positive,votes):
    archived = model.read_votes()
    np.testing.assert_array_equal(model.SEEDS,SEEDS[:len(model.SEEDS)])
    for a in np.intersect1d(model.OPINION,model.TRUST):
        old = archived[:,list(model.OPINION).index(a),list(model.TRUST).index(a)]
        j = list(A).index(a)
        np.testing.assert_array_equal(positive[:len(old),J,j],old.sum(axis=-2))
        np.testing.assert_array_equal(votes[:len(old),J,j],old[:,-1])


def bootstrap(ok, weights):
    # Multiplicities for the same whole-seed resamples across all priors and shifts.
    freq = ok.mean(axis=0)
    estimate = crossing(freq)
    samples = np.stack([crossing((weights @ row)/len(SEEDS))
                        for row in np.moveaxis(ok.astype(float),1,0)],axis=-1)
    return estimate, samples


def results():
    positive, packed, trust = load()
    votes = np.unpackbits(packed,axis=-2,bitorder="little").astype(bool)
    np.testing.assert_array_equal(votes.sum(axis=-2),positive[:,:,:,-1])
    reference(positive,votes)
    maj = np.maximum(positive,N-positive)
    low = maj.min(axis=-1)
    balanced = camps(votes,trust)
    assert not np.any(balanced & (low[...,-1]>=36))
    # A symmetry argument guarantees low probability at zero shift for each uniform row.
    rng=np.random.default_rng(20261226)
    weights=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=BOOT).astype(float)
    grid,points,differences=[],[],[]
    for k,t in enumerate(TIMES):
        for cutoff in ([36,40] if t==500 else [36]):
            ok = low[...,k]>=cutoff
            est,samples=bootstrap(ok,weights)
            for i,label in enumerate(LABELS):
                meta=dict(prior=label,mean_mu=MEAN if label=="two_observed" else 0.,
                          sd=SD[i] if i<len(SD) else TWO_SD,time=t)
                lo,hi,nvalid=interval(samples[:,i])
                points.append(dict(**meta,required_votes=cutoff,a50=est[i],lo=lo,hi=hi,
                                   draws_crossing=nvalid,draws=BOOT))
                if cutoff!=36:
                    continue
                for j,a in enumerate(A):
                    n=int(ok[:,i,j].sum())
                    l,h=wilson(n,len(SEEDS))
                    final = t==TIMES[-1]
                    grid.append(dict(**meta,a=a,seeds=len(SEEDS),consensus=n,frequency=n/len(SEEDS),
                        lo=l,hi=h,unanimous=(low[:,i,j,k]==N).sum(),
                        mean_majority=maj[:,i,j,k].mean()/N,
                        two_camps=balanced[:,i,j].sum() if final else "",
                        trust_fraction=trust[:,i,j,0].mean()/(N*(N-1)) if final else ""))
            for i,j in PAIRS:
                lo,hi,valid=interval(samples[:,i]-samples[:,j])
                differences.append(dict(first=LABELS[i],second=LABELS[j],time=t,required_votes=cutoff,
                    delta_a50=est[i]-est[j],lo=lo,hi=hi,draws_crossing=valid,draws=BOOT))
    return {"grid.csv":table(grid),"boundary.csv":table(points),"paired.csv":table(differences)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    for name,text in results().items():
        if args.check:
            assert (HERE/name).read_text()==text, name
        else:
            (HERE/name).write_text(text)
        print(name, len(text.splitlines())-1, "rows")
