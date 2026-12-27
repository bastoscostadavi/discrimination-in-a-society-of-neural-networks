"""Verify the paused CLI sample and the isolated, partial rematch pilot offline."""
import csv
from pathlib import Path
from design import Society
from pilot import panel

HERE=Path(__file__).resolve().parent


def main():
    with (HERE/'paused.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==600
    histories=[]
    for seed in range(5):
        s=Society(seed)
        h=[s.metrics()]
        for t in range(1,4):
            answers=[]
            for call in s.calls():
                row=rows.pop(0)
                for k in ('seed','round','listener'):
                    assert int(row[k])==call[k]
                answers.append((int(row['view']),int(row['trust'])))
            s.advance(answers)
            h.append(s.metrics())
        histories.append(h)
    assert not rows
    for t,y in enumerate((.571,.571,.571,.570)):
        assert abs(sum(h[t]['mean_majority'] for h in histories)/5-y)<1e-10
    first=panel.first()[-1]
    actual=Society(0).calls()
    assert all(actual[d['listener']]['prompt']==d['prompt'] for d in first.values())
    answers=panel.read("first.csv",first)
    assert sum(answers[k][0]!=r["prior"] for k,r in first.items())==19
    with (HERE/'pilot/second.csv').open() as f:
        subset=list(csv.DictReader(f))
    assert [r['agent'] for r in subset]==[f"q{i:03d}" for i in range(1,55)]
    assert all(0<=int(r[k])<=100 for k in ('view','trust') for r in subset)
    assert {r['agent'] for r in subset}.issubset(panel.rematch())
    print("Checked 600 paused CLI rows and 94 separate pilot responses. Rematch is incomplete.")


if __name__=='__main__':
    main()
