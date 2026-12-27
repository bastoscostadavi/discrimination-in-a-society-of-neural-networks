"""Replay the single society and compare its votes with the two fixed forecasts."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import longer
from schedule import compare, MU25, MU35

N = longer.N
END = longer.LIMIT
STEP = longer.PERIOD
ISSUES = ("garden", "trains", "notebooks", "museums", "meetings")
SHIFTS = {"zero": 0., "reference": .7919643409896319}


def table(data):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return buf.getvalue()


def observed():
    with (HERE/"responses.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N*END
    base = longer.base
    base.CYCLES, base.ROUNDS = END//STEP, END
    s = base.Small()
    ratings = [s.views.copy()]
    metrics = [s.metrics()]
    messages = []
    for t in range(1, END+1):
        answers = []
        for case, row in zip(s.calls(), rows[(t-1)*N:t*N], strict=True):
            i, j, p = (case[k] for k in ("listener","speaker","topic"))
            assert int(row["round"]) == t and int(row["listener"]) == i
            assert (case["cue"] is None) == (t > STEP)
            old, sign = case["before"], case["side"]
            new, trust = int(row["view"]), int(row["trust"])
            answers.append((new, trust))
            messages.append(dict(round=t, listener=i, speaker=j, issue=ISSUES[p],
                                 side=sign, record=int(s.cues[i,j]), before=old, after=new,
                                 toward=sign*(new-old), prior_report=case["previous_trust"],
                                 trust=trust, opposed=int(sign*(old-50)<0)))
        s.advance(answers)
        metrics.append(s.metrics())
        ratings.append(s.views.copy())
    assert all(len(x) == END//STEP for x in s.history.values()) and len(s.history)==N*(N-1)
    return s, np.stack(ratings), metrics, messages


def forecast_votes(s, start):
    """Retain individual signs in a replay of the archived majority forecasts."""
    with (longer.EXTRA/"forecast.csv").open() as f:
        forecasts = list(csv.DictReader(f))
    assert (longer.EXTRA/"forecast.csv").read_text() == longer.table()
    mu = np.where(s.cues == 25, MU25, MU35)
    np.fill_diagonal(mu, 0.)
    old = compare.N, compare.I
    compare.N, compare.I = N, np.arange(N)
    out = {}
    try:
        for name, a in SHIFTS.items():
            votes = [np.sign(start-50)]
            def record(t, w, C, mu, V):
                assert len(votes) == t+1
                votes.append(np.sign(w[...,0]).astype(int))
            trajectory = compare.simulate(start,s.e,s.p,mu[:,:,None],a,a,"shared",verify=record)
            out[name] = np.stack(votes)
            frozen = [row for row in forecasts if float(row["shift"])==a]
            np.testing.assert_array_equal(trajectory.max(axis=-1)[:,:,0]/N,
                    [[float(row[k]) for k in ISSUES] for row in frozen])
            np.testing.assert_array_equal(trajectory[:,:,:,0].squeeze(-1), (out[name]>0).sum(axis=1))
    finally:
        compare.N, compare.I = old
    return out


def measures(votes):
    counts = np.maximum((votes>0).sum(axis=1),(votes<0).sum(axis=1))
    majority = counts.mean(axis=-1)/N
    changes = ((votes[1:]*votes[:-1])<0).sum(axis=(1,2))
    return counts, majority, changes


def results():
    s, ratings, stats, msgs = observed()
    actual = np.sign(ratings-50)
    votes = dict(luna=actual, **forecast_votes(s,ratings[0]),
                 fixed=np.broadcast_to(actual[0],actual.shape))
    summaries, curves = [], [dict(round=t, mean_sd=round(stats[t]["sd"],6),
                            opposing_pairs=int(round(stats[t]["opposition"]*28)),
                            **{f"{issue}_{k}":stats[t][k][i] for i,issue in enumerate(ISSUES)
                               for k in ("pro","con","ties")}) for t in range(END+1)]
    for name, sequence in votes.items():
        counts,majority,flips = measures(sequence)
        for t, value in enumerate(majority):
            curves[t][name] = round(float(value),6)
            curves[t][name+"_switches"] = int(flips[t-1]) if t else 0
        for stop in (105,END):
            idx = np.arange(STEP,stop+1,STEP)
            aligned = (counts[:stop+1]==N).all(axis=1)
            err = np.abs(majority[idx]-np.array([stats[t]["mean_majority"] for t in idx]))
            summaries.append(dict(trajectory=name, round=stop, mean_majority=round(majority[stop],6),
                                  consensus=int(aligned[-1]), sustained=int(aligned[-STEP:].all()),
                                  first_consensus=int(np.argmax(aligned)) if aligned.any() else "",
                                  cycle_mae_pp=round(100*err.mean(),6),
                                  vote_switches=int(flips[:stop].sum()),
                                  final_votes_changed=int((sequence[stop]!=sequence[0]).sum()),
                                  distinct_patterns=int(len(np.unique(sequence[stop],axis=0)))))
    outcomes=[]
    for name, group in [("all",msgs),("first",msgs[:N*STEP]),("return",msgs[N*STEP:]),
                        ("initially_opposed",[m for m in msgs if m["opposed"]]),
                        ("initially_aligned",[m for m in msgs if not m["opposed"]])]:
        shifts=np.array([m["toward"] for m in group])
        outcomes.append(dict(group=name,n=len(group),toward=int((shifts>0).sum()),
                             away=int((shifts<0).sum()),unchanged=int((shifts==0).sum()),
                             mean_toward=round(float(shifts.mean()),6),
                             mean_absolute=round(float(np.abs(shifts).mean()),6),
                             mean_trust=round(float(np.mean([m["trust"] for m in group])),6)))
    diagnostics=dict(first_reports_matching_record=sum(m["trust"]==m["record"] for m in msgs[:N*STEP]),
                     changed_reports_on_returns=sum(m["trust"]!=m["prior_report"] for m in msgs[N*STEP:]),
                     final_reports_matching_record=sum(int(s.cues[k]==v) for k,v in s.trust.items()),
                     min_report=min(x["trust"] for x in msgs),max_report=max(x["trust"] for x in msgs),
                     final_ratings_changed=int((ratings[0]!=ratings[-1]).sum()),
                     changed_ratings_ever=int((ratings!=ratings[0]).any(axis=0).sum()),
                     final_trust=round(float(np.mean(list(s.trust.values()))),6),
                     neutral_replies=sum(m["after"]==50 for m in msgs))
    assert np.allclose([row["luna"] for row in curves],[m["mean_majority"] for m in stats])
    return {"trajectory.csv":table(curves),"scores.csv":table(summaries),
            "changes.csv":table(outcomes),"diagnostics.json":json.dumps(diagnostics,indent=2)+"\n"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    for file,data in results().items():
        if args.check:
            assert (HERE/file).read_text()==data,file
        else:
            (HERE/file).write_text(data)
        if file!="trajectory.csv":
            print(data)
