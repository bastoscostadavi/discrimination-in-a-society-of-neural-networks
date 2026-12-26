"""Compare message-side effects in three earlier studies, preserving each task's units."""
from collections import defaultdict
import csv
import io
import json
import statistics

from calibration import HERE, TARGET, expected, panel
import numpy as np
from scipy.special import ndtr


def records():
    root = HERE.parents[2]
    groups = defaultdict(dict)
    with (root / "llm-coupled-dynamics/notebooks/local_messages.csv").open() as f:
        for r in csv.DictReader(f):
            key = ("haiku_files",r["arm"],r["key"])
            groups[key][int(r["side"])] = float(r["p1"])
    assert len(groups)==96
    with (root / "llm-coupled-dynamics/notebooks/local_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            sides = groups["haiku_files",r["arm"],r["key"]]
            assert (sides[1]-sides[-1])/2 == float(r["half_message_effect"])
    for r in json.loads((root / "submissions/icml/analysis/luna/measurements.json").read_text()):
        key = ("luna_ratings",r["trust"],f"{r['topic']}-{r['view']}-{r['rep']}")
        groups[key][r["side"]] = r["view_after"]
    assert len(groups)==306
    with (root / "llm-opinion-modulation/data/rows/opinion.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            assert not r["censored"] and r["track_total"]==20
            key = ("luna_records",r["k"],f"{r['world']}-{r['s']}-{r['flip']}")
            groups[key][r["sign"]] = r["d_lean"]
    assert len(groups)==581
    for (study,cue,block), x in groups.items():
        assert set(x)=={-1,1}
        yield [study,cue,block,round((x[1]-x[-1])/2,8)]


def csv_text(header, rows):
    f = io.StringIO()
    w = csv.writer(f,lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return f.getvalue()


def summary():
    with (HERE / "archive-pairs.csv").open() as stream:
        datasets = defaultdict(list)
        seen = set()
        for row in csv.DictReader(stream):
            key = row["study"],row["cue"]
            assert (key,row["block"]) not in seen
            seen.add((key,row["block"]))
            datasets[key].append(float(row["half_difference"]))
    assert len(seen)==581
    for (study, cue), a in sorted(datasets.items(), key=lambda p:(p[0][0], -1 if p[0][1]=="default" else int(p[0][1]))):
        units = "evidence" if study=="luna_records" else "points"
        yield [study,cue,units,len(a),sum(v<0 for v in a),a.count(0.),sum(v>0 for v in a),
               round(statistics.mean(a),5)]


def targets():
    for mu in TARGET:
        q = ndtr(-mu/np.sqrt(2))
        yield [round(float(v),6) for v in (mu,q,2*q-1,expected(35,mu),expected(35,mu,"no_shift"))]


def examples():
    # Illustrations from the training set, not a chosen six-level mapping.
    cases = [c for c in panel() if c.topic==1 and c.prior==20 and c.cue in (15,50,85)]
    return "\n\n".join(c.render(side, mode).rstrip()
                       for mode in ("arguments","votes") for c in cases for side in (-1,1))+"\n"


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",action="store_true",help="Compare with the three local source archives")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()

    def save(file,content):
        path=HERE/file
        if args.check:
            assert path.read_text()==content, file
        else:
            path.write_text(content)
    if args.original:
        save("archive-pairs.csv",csv_text(["study","cue","block","half_difference"],records()))
    save("archive-summary.csv",csv_text(["study","cue","units","n","negative","zero","positive","mean"],summary()))
    save("targets.csv",csv_text(["mu","reliability","signed_trust","D35_shared","D35_zero_shift"],targets()))
    save("prompts.txt",examples())
    print("Checked historical contrasts, calibration targets and example prompts.")
