"""Recover the prompt assignment and score complete single-exposure panels."""
import argparse
import csv
import hashlib
import io
import json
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


def analyze(source, mode="arguments", selected=None, folder=None):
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
    if selected is None:
        selection = cal.choose(estimates)
        verdict = dict(phase="calibration",selected=selection)
    else:
        verdict = dict(phase="validation",selected=selected,**cal.evaluate(selected,estimates))
    return {"pairs.csv":table(details),"estimates.csv":table(list(estimates.values())),
            "decision.json":json.dumps(verdict,indent=2)+"\n"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--prompts",type=Path)
    args=parser.parse_args()
    results = analyze(HERE/"responses.csv",folder=args.prompts)
    for name,text in results.items():
        if args.check:
            assert (HERE/name).read_text()==text,name
        else:
            (HERE/name).write_text(text)
    print(results["decision.json"])
