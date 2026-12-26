"""Collect and audit first-contact pairs. No population calls are made."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import importlib.util
import json
from pathlib import Path
import random

from calibration import HERE, TWOSIDES, choose, evaluate, panel, summarize, assignment


def transport(folder):
    # Reuse the isolated Haiku wrapper, two-line parser and receipt format.
    # Load a private module instance and direct all writes into this study.
    path = HERE.parent / "cross-topic/study.py"
    spec = importlib.util.spec_from_file_location("haiku_transport", path)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    client.HERE = HERE
    client.RAW = folder / "receipts"
    return client


def write(path, records):
    it = iter(records)
    first = next(it)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=first, lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def collect_phase(client, cases, mode, workers, submit):
    replies, jobs = {}, []
    for case in cases:
        for side in TWOSIDES:
            stage = "plus" if side == 1 else "minus"
            message = case.render(side, mode)
            path = client.RAW / f"{case.key}-{stage}.json"
            if not path.exists():
                jobs.append((case.key,stage,message))
                continue
            raw = json.loads(path.read_text())
            r = raw["data"]
            if (r["case"],r["stage"],r["prompt"]) != (case.key,stage,message):
                raise ValueError(f"Unexpected case or prompt in {path.name}")
            replies[case.key,side] = client.parse(raw)
    print(f"{cases[0].phase} / {mode}: {len(replies)} of {2*len(cases)} verified",flush=True)
    if jobs and submit:
        random.Random(20261226).shuffle(jobs)
        client.collect(jobs[0])  # Check model, format and sign-in before parallelizing.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j in range(1, len(jobs), workers):
                list(pool.map(client.collect, jobs[j:j+workers]))
        return collect_phase(client,cases,mode,workers,False)
    return replies if not jobs else None


def experiment(mode, workers, submit):
    folder = HERE / "live" / mode
    client = transport(folder)
    client.RAW.mkdir(exist_ok=True,parents=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = None
        output = folder / "assignment.csv"
        for phase in ("train","test"):
            cases = list(panel(selected))
            answers = collect_phase(client,cases,mode,workers,submit)
            if answers is None:
                print("Incomplete phase. No assignment.")
                return
            details, estimates = summarize(cases,answers)
            if submit:
                write(folder / f"{phase}-pairs.csv",details)
                write(folder / f"{phase}-estimates.csv",estimates.values())
            if phase=="train":
                selected = choose(estimates)
                if not selected:
                    print("No ordered grid of both signs. No assignment.")
                    return
                print("Selected records:", selected)
                if submit:
                    (folder/"selected.json").write_text(json.dumps(selected)+"\n")
            else:
                result = evaluate(selected,estimates)
                print(result)
                if submit:
                    (folder/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
                if not submit:
                    if result["passed"]:
                        actual = []
                        if output.exists():
                            with output.open() as f:
                                actual = list(csv.DictReader(f))
                        expected = [{k:str(v) for k,v in r.items()} for r in assignment(selected)]
                        if actual != expected:
                            raise ValueError("Assignment missing or inconsistent. Rerun collection to rebuild it.")
                        print("Verified 7,800 directed first-contact assignments.")
                    return
                if result["passed"]:
                    write(output,assignment(selected))
                    print("Saved 7,800 directed first-contact assignments.")
                else:
                    print("Held-out calibration failed. No assignment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","status"))
    parser.add_argument("--mode",choices=("arguments","votes"),default="arguments")
    parser.add_argument("--workers",type=int,choices=range(1,17),default=4)
    args = parser.parse_args()
    try:
        experiment(args.mode,args.workers,args.command=="run")
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from None
