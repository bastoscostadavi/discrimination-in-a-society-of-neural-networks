"""Horizon sensitivity with the eight-agent protocol, paired fresh model simulations."""
import argparse
import csv
import io

from schedule import HERE, layout, np, compare, MU25,MU35

A=np.array([0.,.30,.5,.7919643409896319])
T=[35,70,105,140,175,210,245,280]
SEEDS=np.arange(1,1001)
N=8


def evaluate(seeds,cycles):
    v,e,p,cues=(np.stack(values) for values in zip(*(layout(N,cycles,int(s)) for s in seeds),strict=True))
    b=np.arange(len(seeds))[:,None]
    i=np.arange(N)[None,:]
    w=np.repeat((compare.ROOT2*compare.ndtri(v/100))[...,None],len(A),axis=-1)
    C=np.ones_like(w)
    mu=np.repeat(np.where(cues==25,MU25,MU35)[...,None],len(A),axis=-1)
    V=np.ones_like(mu)
    def measure():
        return np.maximum((w>0).sum(axis=1),(w<0).sum(axis=1)).astype(np.uint8)
    counts=[measure()]
    for t in range(cycles*7):
        j=e[:,t,:]
        q=p[:,t,:]
        edge=b,i,j
        here=b,i,q
        sign=np.where(w[b,j,q]>=0,1,-1)
        c,d=C[here],V[edge]
        gc,gv=np.sqrt(1+c),np.sqrt(1+d)
        h,k=sign*w[here]/gc+A,mu[edge]/gv
        fw,fc=compare.response(h,k)
        fm,fv=compare.response(k,h)
        w[here]+=sign*c/gc*fw
        C[here]+=c*c/(1+c)*fc
        mu[edge]+=d/gv*fm
        V[edge]+=d*d/(1+d)*fv
        counts.append(measure())
    assert C.min()>0 and V.min()>0 and np.isfinite(w).all() and np.isfinite(mu).all()
    return np.stack(counts,axis=1)


def validate():
    counts=evaluate([0,1,999],40)
    old=compare.N,compare.I
    compare.N,compare.I=N,np.arange(N)
    try:
        for i,s in enumerate((0,1,999)):
            v,e,p,cues=layout(N,40,s)
            mu=np.where(cues==25,MU25,MU35)
            for j,a in enumerate(A):
                trace=compare.simulate(v,e,p,mu[:,:,None],a,a,"shared")
                np.testing.assert_array_equal(counts[i,:,:,j],trace.max(-1)[:,:,0])
    finally:
        compare.N,compare.I=old
    with (HERE/"forecast.csv").open() as f:
        for row in csv.DictReader(f):
            j=list(A).index(float(row["shift"]))
            m=counts[0,int(row["round"]),:,j]
            np.testing.assert_array_equal(m/8,[float(row[k]) for k in list(row)[4:]])
    return counts[:1]


def summarize(counts,scope):
    out=[]
    mean=counts.mean(axis=2)/8
    all_issues=counts.min(axis=2)==8
    for t in T:
        for j,a in enumerate(A):
            diff=mean[:,t,j]-mean[:,t,0]
            row=dict(sample=scope,n=len(diff),round=t,shift=a,
                     mean_majority=mean[:,t,j].mean(),consensus=all_issues[:,t,j].sum(),
                     sustained=all_issues[:,t-6:t+1,j].all(axis=1).sum(),
                     at_least_80=(mean[:,t,j]>=.8).sum(),mean_gap=diff.mean(),
                     median_gap=np.median(diff),gap_ge_20=(np.round(diff,5)>=.20).sum(),
                     both_consensus=(all_issues[:,t,j] & all_issues[:,t,0]).sum(),
                     only_shift=(all_issues[:,t,j] & ~all_issues[:,t,0]).sum(),
                     only_zero=(~all_issues[:,t,j] & all_issues[:,t,0]).sum())
            out.append({k:round(float(v),9) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
    return out


def results():
    fixed=validate()
    samples=np.concatenate([evaluate(batch,40) for batch in np.split(SEEDS,10)])
    rows=summarize(fixed,"chosen")+summarize(samples,"fresh")
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=results()
    path=HERE/"horizon.csv"
    if args.check:
        assert path.read_text()==out
    else:
        path.write_text(out)
    print("Checked 1000 fresh layouts and the original forecast across 40 cycles.")
