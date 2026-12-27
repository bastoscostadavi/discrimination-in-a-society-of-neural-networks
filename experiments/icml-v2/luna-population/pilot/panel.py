"""Generate isolated prompts for the pre-specified rematch pilot on layout zero."""
import csv
import random
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from design import calibration as cal, compare, np, POP, WEIGHT


def first():
    with np.load(POP/"observations.npz") as f:
        v,e,p = compare.design(dict(f),0,5)
    quantile = compare.prior(e,40,0)[:,:,0]
    out = []
    for i in range(40):
        j,q = int(e[0,i]),int(p[0,i])
        sign = 1 if v[j,q]>=50 else -1
        cue = 25 if quantile[i,j]>1-2*WEIGHT else 35
        text = cal.prompt(v[i].tolist(),i,j,q,sign,cue)
        out.append(dict(listener=i,speaker=j,topic=q,side=sign,cue=cue,
                        prior=int(v[i,q]),prompt=text))
    random.Random(20261227).shuffle(out)
    return v,e,p,{f"p{k:03d}":d for k,d in enumerate(out,1)}


def read(name,design):
    a={}
    with (HERE/name).open() as stream:
        for row in csv.DictReader(stream):
            k=row["agent"]
            if k in a or k not in design:
                raise ValueError(k)
            a[k]=tuple(int(row[f]) for f in ("view","trust"))
            if not all(0<=x<=100 for x in a[k]):
                raise ValueError(k)
    if set(a)!=set(design):
        raise ValueError("Incomplete panel")
    return a


def rematch():
    v,e,p,rows=first()
    responses=read("first.csv",rows)
    for k,d in rows.items():
        v[d["listener"],d["topic"]] = responses[k][0]
    out=[]
    for k,d in rows.items():
        i,j,q=(d[x] for x in ("listener","speaker","topic"))
        topic=next((int(t) for peer,t in zip(e[1:,i],p[1:,i]) if peer==j and t!=q),(q+1)%5)
        side=1 if v[j,topic]>=50 else -1
        for arm in ("memory","fresh"):
            kw = (dict(history=[(q,d["side"])],trust=responses[k][1]) if arm=="memory" else {})
            text=cal.prompt(v[i].tolist(),i,j,topic,side,d["cue"],**kw)
            out.append(dict(first=k,arm=arm,listener=i,speaker=j,topic=topic,side=side,
                            prior=int(v[i,topic]),prompt=text))
    random.Random(20261228).shuffle(out)
    return {f"q{k:03d}":d for k,d in enumerate(out,1)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--returning",action="store_true")
    args=p.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    for k,row in (rematch() if args.returning else first()[-1]).items():
        path=args.folder/k
        if path.exists() and path.read_text()!=row["prompt"]:
            raise FileExistsError(k)
        path.write_text(row["prompt"])
