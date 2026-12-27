"""Run one independent eight-agent society for 105 synchronous rounds."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
from contextlib import closing

from schedule import HERE,layout,forecasts,np
from design import calibration
import collect as c

N, CYCLES, PERIOD = 8, 15, 7
ROUNDS=CYCLES*PERIOD
DATA=HERE/"live"


class Small:
    def __init__(self,seed=0):
        if seed!=0:
            raise ValueError("One fixed layout")
        self.t=0
        self.seed=seed
        self.views,self.e,self.p,self.cues=layout(N,CYCLES)
        self.trust={}
        self.history={}

    def calls(self):
        if self.t==ROUNDS:
            return []
        cases=[]
        for i in range(N):
            j,q=int(self.e[self.t,i]),int(self.p[self.t,i])
            side=1 if self.views[j,q]>=50 else -1
            history=self.history.get((i,j),[])
            assert len(history)==self.t//PERIOD
            cue=None if history else int(self.cues[i,j])
            last=self.trust.get((i,j))
            prompt=calibration.prompt(self.views[i].tolist(),i,j,q,side,cue or "none",
                                      history=history,trust=last)
            assert prompt.count("one of 40 agents")==1
            cases.append(dict(seed=0,round=self.t+1,listener=i,speaker=j,topic=q,side=side,
                        before=int(self.views[i,q]),cue=cue,previous_trust=last,
                        prompt=prompt.replace("one of 40 agents","one of 8 agents")))
        return cases

    def advance(self,answers):
        calls=self.calls()
        if (not calls or len(answers)!=N or
            any(len(a)!=2 or not all(type(x) is int and 0<=x<=100 for x in a) for a in answers)):
            raise ValueError("Expected eight valid replies")
        for d,(rating,trust) in zip(calls,answers,strict=True):
            i,j,q=d["listener"],d["speaker"],d["topic"]
            self.views[i,q]=rating
            self.history.setdefault((i,j),[]).append((q,d["side"]))
            self.trust[i,j]=trust
        self.t+=1

    def metrics(self):
        v=self.views
        pro,con=(v>50).sum(0),(v<50).sum(0)
        major=np.maximum(pro,con)/N
        x=v-50
        x=x[(x!=0).any(axis=1)]
        dots=(x@x.T)[np.triu_indices(len(x),1)]
        return dict(round=self.t,mean_majority=round(float(major.mean()),6),
                    by_issue=major.tolist(),pro=pro.tolist(),con=con.tolist(),
                    ties=(N-pro-con).tolist(),consensus=int(np.all(major>=.9)),
                    sd=float(np.std(v,axis=0).mean()),
                    opposition=float((dots<0).mean()) if len(dots) else None)


def expected():
    out=io.StringIO()
    w=csv.writer(out,lineterminator="\n")
    w.writerow(["shift","round","majority","consensus","garden","trains","notebooks","museums","meetings"])
    for a,trace in forecasts(N,CYCLES).items():
        for t,row in enumerate(trace):
            maj=row[:,0].max(axis=-1)/N
            w.writerow([a,t,round(float(maj.mean()),6),int(maj.min()>=.9),*maj])
    return out.getvalue()


def spec():
    return dict(protocol="one-society-eight-agents-v1",model=c.MODEL,effort=c.EFFORT,
                wrapper=c.WRAPPER,disabled=c.DISABLE,n=N,rounds=ROUNDS,seed=0,
                target=N*ROUNDS,sources={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()
                   for p in ("run.py","schedule.py","../design.py","../collect.py",
                            "../../populations/compare.py","../../initial-trust/calibration.py",
                            "../../cross-topic/topics.json","forecast.csv")})


def summary(h):
    result=dict(verified=h[-1]["round"]*N,target=N*ROUNDS,last=h[-1],
                final=len(h)==ROUNDS+1,sustained_last_cycle=None)
    if len(h)==ROUNDS+1:
        result["sustained_last_cycle"]=all(x["consensus"] for x in h[-PERIOD:])
    errors={}
    with (HERE/"forecast.csv").open() as f:
        for r in csv.DictReader(f):
            t=int(r["round"])
            if 0<t<len(h) and t%PERIOD==0:
                errors.setdefault(r["shift"],[]).append(abs(float(r["majority"])-h[t]["mean_majority"]))
    result["cycle_endpoint_mae"]={a:sum(err)/len(err) for a,err in errors.items()}
    return result


def save(folder,histories,saved):
    h=histories[0]
    result=summary(h)
    result["verified"]+=len(saved)
    for name,obj in (("metrics.json",h),("progress.json",result)):
        tmp=folder/(name+".tmp")
        tmp.write_text(json.dumps(obj,allow_nan=False)+"\n")
        tmp.replace(folder/name)
    print(c.now(),f"Round {h[-1]['round']}/{ROUNDS}, {result['verified']}/{N*ROUNDS} replies, "
          f"mean majority {h[-1]['mean_majority']:.1%}",flush=True)


def configure():
    # Separate process, design fingerprint, lock, database and pause switch for this study.
    c.N=N
    c.ROUNDS=ROUNDS
    c.SEEDS=range(1)
    c.TOTAL=N*ROUNDS
    c.Society=Small
    c.manifest=spec
    c.output=save


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["run","verify","status","forecast","check"])
    opt=ap.parse_args()
    if opt.action=="forecast":
        (HERE/"forecast.csv").write_text(expected())
        return
    if expected()!=(HERE/"forecast.csv").read_text():
        raise RuntimeError("Forecast failed to reproduce")
    configure()
    if opt.action=="check":
        print("Fixed model forecasts verified")
        return
    if opt.action=="run":
        DATA.mkdir(exist_ok=True,parents=True)
        with (DATA/".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with closing(c.open_db(DATA,True)) as db:
                c.collect(db,DATA,N,ROUNDS)
        return
    if not (DATA/"responses.sqlite3").exists():
        print("No CLI responses collected")
        return
    with closing(c.open_db(DATA)) as db:
        _,hist,pending=c.replay(db)
        print(c.progress(hist,pending))
        print(summary(hist[0]))


if __name__=="__main__":
    main()
