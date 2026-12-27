"""Paired comparison of the 40 memory and refreshed record prompts."""
import argparse
import io
import csv
from pathlib import Path
from panel import first, rematch, read, HERE, np
from design import Society


def score(folder=None):
    initial=first()[-1]
    answers=read("first.csv",initial)
    contexts=rematch()
    follow=read("second.csv",contexts)
    s=Society(0)
    scheduled=s.calls()
    assert all(scheduled[d["listener"]]["prompt"]==d["prompt"] for d in initial.values())
    if folder:
        assert all((folder/k).read_text()==v["prompt"] for k,v in {**initial,**contexts}.items())
    assert len({v["prompt"] for v in list(initial.values())+list(contexts.values())})==120
    s.advance([answers[k] for k in sorted(initial,key=lambda k:initial[k]["listener"])])
    pairs=[]
    for k,d in initial.items():
        ids={v["arm"]:key for key,v in contexts.items() if v["first"]==k}
        m,f=ids["memory"],ids["fresh"]
        current=contexts[m]
        for key in ("listener","speaker","topic","side","prior"):
            assert current[key]==contexts[f][key]
        assert current["topic"]!=d["topic"]
        assert current["prior"]==s.views[d["listener"],current["topic"]]
        assert current["side"]==(1 if s.views[d["speaker"],current["topic"]]>=50 else -1)
        mem_move=current["side"]*(follow[m][0]-current["prior"])
        fresh_move=current["side"]*(follow[f][0]-current["prior"])
        pairs.append(dict(first=k,listener=d["listener"],speaker=d["speaker"],record=d["cue"],
                          topic1=d["topic"],side1=d["side"],before1=d["prior"],after1=answers[k][0],
                          trust1=answers[k][1],agreed1=int(d["side"]*(d["prior"]-50)>0),
                          topic2=current["topic"],side2=current["side"],before2=current["prior"],
                          memory=m,fresh=f,view_memory=follow[m][0],view_fresh=follow[f][0],
                          trust_memory=follow[m][1],trust_fresh=follow[f][1],
                          memory_move=mem_move,fresh_move=fresh_move,difference=mem_move-fresh_move))
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(pairs[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(pairs)
    for group in (None,0,1):
        rows=[r for r in pairs if group is None or r["agreed1"]==group]
        delta=np.array([r["difference"] for r in rows])
        print(group,len(rows),[(key,np.mean([r[key] for r in rows])) for key in
               ("memory_move","fresh_move","difference")],(delta<0).sum(),(delta==0).sum(),(delta>0).sum())
    return out.getvalue()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--prompts",type=Path)
    args=p.parse_args()
    output=score(args.prompts)
    path=HERE/"pairs.csv"
    if args.check:
        assert path.read_text()==output
    else:
        path.write_text(output)
