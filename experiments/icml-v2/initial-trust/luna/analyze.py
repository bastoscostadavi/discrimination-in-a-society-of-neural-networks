"""Recover the prompt assignment and score complete single-exposure panels."""
import argparse
import csv
import hashlib
import io
import json
from math import erf
from pathlib import Path
from statistics import mean

from panel import HERE, cal, cases


def read(path, mode="arguments", selected=None, folder=None):
    design = cases(mode,selected)
    seen, replies, ids, digests = set(), {}, {}, set()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            name = row["agent"]
            if name in seen or name not in design:
                raise ValueError(f"Duplicate or unknown exposure {name}")
            c,s = design[name]
            answer = tuple(int(row[k]) for k in ("view","trust"))
            if not all(0<=v<=100 for v in answer):
                raise ValueError(f"Bad response {name}")
            prompt = c.render(s,mode).encode()
            if folder and (folder/name).read_bytes()!=prompt:
                raise ValueError(f"Changed prompt {name}")
            seen.add(name)
            digests.add(hashlib.sha256(prompt).digest())
            replies[c.key,s] = answer
            ids[c.key,s] = name
    if seen != set(design) or len(replies)!=len(design) or len(digests)!=len(design):
        raise ValueError(f"Need {len(design)} distinct exposures, got {len(seen)} rows")
    return replies, ids


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})
    return stream.getvalue()


def scores(source, mode="arguments", selected=None, folder=None):
    replies, ids = read(source,mode,selected,folder)
    pairs = list(cal.panel(selected))
    details, estimates = cal.summarize(pairs,replies)
    for case,r in zip(pairs,details,strict=True):
        r["plus"] = ids[case.key,1]
        r["minus"] = ids[case.key,-1]
    for cue,r in estimates.items():
        group = [x for x in details if x["cue"]==cue]
        r["post_trust"] = mean((x["trust_plus"]+x["trust_minus"])/2 for x in group)
        r["unchanged"] = sum(x["view_"+sign]==x["prior"] for x in group for sign in ("plus","minus"))
    return details, estimates


def centered(e, w, field):
    a, b = (e[k][field] for k in (25, 35))
    average = w*a + (1-w)*b
    spread = (w*(1-w))**0.5*abs(a-b)
    # 2 Phi(-mu / sqrt(2)) - 1 = erf(-mu / 2). Average after transforming.
    signed = w*erf(-a/2) + (1-w)*erf(-b/2)
    delta = w*e[25]["mean_delta"] + (1-w)*e[35]["mean_delta"]
    signs = a>0>b and e[25]["mean_delta"]<0<e[35]["mean_delta"]
    return dict(probability_25=w, mu25=a, mu35=b, mean_mu=average, sd_mu=spread,
                mean_signed_trust=signed, mean_delta=delta,
                signs=signs, passes=signs and abs(average)<=1/12)


def analyze(folder=None):
    details, train = scores(HERE/"responses.csv",folder=folder)
    selection = cal.choose(train)
    verdict = dict(phase="calibration",selected=selection)
    results = {"pairs.csv":table(details),"estimates.csv":table(list(train.values())),
               "decision.json":json.dumps(verdict,indent=2)+"\n"}
    # An exploratory two-level intervention, distinct from the six-level test.
    w = -train[35]["mu"]/(train[25]["mu"]-train[35]["mu"])
    assert 0<w<1
    other, test = scores(HERE/"heldout.csv",selected=(25,35),folder=folder)
    results["heldout-pairs.csv"] = table(other)
    results["heldout-estimates.csv"] = table(list(test.values()))
    checks, exclusions = [], []
    for phase,data,e in (("calibration",details,train),("heldout",other,test)):
        for prob in (w,0.5):
            for field in ("mu","mu_zero_shift"):
                checks.append(dict(phase=phase,field=field,**centered(e,prob,field)))
        for topic in cal.TOPICS:
            sub = [x for x in data if x["topic"]!=topic]
            drop = {}
            for cue in e:
                rows = [r for r in sub if r["cue"]==cue]
                v,d = (cal.np.array([r[k] for r in rows]) for k in ("prior","delta"))
                mu,_ = cal.estimate(v,d,"a_only")
                drop[cue]=dict(mu=mu,mean_delta=float(d.mean()))
                exclusions.append(dict(phase=phase,excluded=topic,cue=cue,**drop[cue]))
            checks.append(dict(phase=phase+"-without-"+topic,field="mu",**centered(drop,w,"mu")))
    results["centering.csv"] = table(checks)
    results["omit-topic.csv"] = table(exclusions)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--prompts",type=Path)
    args=parser.parse_args()
    results = analyze(folder=args.prompts)
    for name,text in results.items():
        if args.check:
            assert (HERE/name).read_text()==text,name
        else:
            (HERE/name).write_text(text)
    print(results["decision.json"])
