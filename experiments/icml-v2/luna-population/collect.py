"""Checkpoint and verify the 5 x 585 x 40 Luna study. Only 'run' makes calls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import zlib

from design import HERE, Society, N, ROUNDS

LIVE = HERE/"live"
APP = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
MODEL, EFFORT = "gpt-6-luna", "medium"
SEEDS = range(5)
TOTAL = len(SEEDS)*N*ROUNDS
WRAPPER = ("You are a participant in a research study. The message below is addressed to you. "
           "Answer it yourself, in your own judgement, exactly as it asks. Return only your answer.\n\n")
DISABLE = ("apps browser_use browser_use_external computer_use image_generation multi_agent "
           "plugins remote_plugin shell_tool skill_search unified_exec workspace_dependencies").split()


def command(exe,folder):
    args = [exe,"exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check",
            "--json","-c",'web_search="disabled"']
    for feature in DISABLE:
        args += ["--disable",feature]
    return args+["-m",MODEL,"-c",f"model_reasoning_effort={EFFORT}","-s","read-only",
                 "-C",str(folder),"-o",str(folder/"answer.txt"),"-"]


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def manifest():
    sources = ["design.py","../initial-trust/calibration.py","../cross-topic/topics.json",
               "../populations/observations.npz","../populations/compare.py","forecast.csv"]
    return dict(version=1,model=MODEL,effort=EFFORT,wrapper=WRAPPER,disabled=DISABLE,
                layouts=list(SEEDS),rounds=ROUNDS,n=N,target=TOTAL,
                sources={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in sources})


def now():
    return datetime.now(timezone.utc).isoformat()


def query(call):
    exe = APP if os.access(APP,os.X_OK) else shutil.which("codex")
    if not exe:
        raise FileNotFoundError("Codex CLI is missing")
    with tempfile.TemporaryDirectory(prefix="luna-contact-") as d:
        folder = Path(d)
        cmd = command(exe,folder)
        started = now()
        try:
            r = subprocess.run(cmd,cwd=d,input=WRAPPER+call["prompt"],capture_output=True,
                               text=True,timeout=300)
            code, out, err = r.returncode,r.stdout,r.stderr
        except subprocess.TimeoutExpired as ex:
            code = -1
            out,err = ((x or b"").decode(errors="replace") if not isinstance(x,str) else x
                       for x in [ex.stdout,ex.stderr])
        path = folder/"answer.txt"
        return dict(call=call,started=started,ended=now(),cmd=cmd,request_hash=digest(WRAPPER+call["prompt"]),
                    returncode=code,stdout=out,stderr=err,reply=path.read_text() if path.is_file() else "")


def validate(call, receipt):
    if call!=receipt["call"] or digest(WRAPPER+call["prompt"])!=receipt["request_hash"]:
        raise ValueError("prompt or assignment mismatch")
    cmd=receipt["cmd"]
    if cmd!=command(cmd[0],Path(cmd[-4])):
        raise ValueError("unexpected CLI configuration")
    if receipt["returncode"]:
        raise ValueError("CLI exit "+str(receipt["returncode"]))
    events=[json.loads(line) for line in receipt["stdout"].splitlines() if line.strip()]
    threads=[e["thread_id"] for e in events if e.get("type")=="thread.started"]
    if len(threads)!=1 or not threads[0] or sum(e.get("type")=="turn.completed" for e in events)!=1:
        raise ValueError("incomplete event stream")
    for event in events:
        if event.get("type")=="turn.failed":
            raise ValueError("failed turn")
        item=event.get("item")
        if not item or item.get("type") in ("agent_message","reasoning"):
            continue
        if item.get("type")=="error" and item.get("message","").startswith("Falling back from WebSockets to HTTPS transport."):
            continue
        raise ValueError("tool or error event")
    answer=receipt["reply"]
    m=re.fullmatch(r"\s*VIEW:[ \t]*(100|[0-9]{1,2})[ \t]*\r?\nTRUST:[ \t]*(100|[0-9]{1,2})\s*",answer)
    if not m:
        raise ValueError("invalid answer")
    messages=[e["item"].get("text") for e in events if e.get("type")=="item.completed"
              and (e.get("item") or {}).get("type")=="agent_message"]
    if messages and (messages[-1] or "").strip()!=answer.strip():
        raise ValueError("answer does not match transcript")
    return tuple(map(int,m.groups())),threads[0]


def open_db(folder,write=False):
    dbfile=folder/"responses.sqlite3"
    if write:
        folder.mkdir(exist_ok=True,parents=True)
        db=sqlite3.connect(dbfile)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, spec BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS reply(seed INTEGER, t INTEGER, listener INTEGER, tid TEXT UNIQUE,
                hash TEXT, raw BLOB, PRIMARY KEY(seed,t,listener));
            CREATE TABLE IF NOT EXISTS failure(when_utc TEXT, reason TEXT, raw BLOB);""")
        db.execute("INSERT OR IGNORE INTO settings VALUES(1,?)",(canonical(manifest()),))
        db.commit()
    else:
        db=sqlite3.connect(dbfile.resolve().as_uri()+"?mode=ro",uri=True)
        db.execute("BEGIN")
    if db.execute("SELECT spec FROM settings WHERE id=1").fetchone()!=(canonical(manifest()),):
        db.close()
        raise ValueError("Population design or source snapshot has changed")
    return db


def key(c):
    return c["seed"],c["round"],c["listener"]


def persist(db,c,r):
    raw=zlib.compress(canonical(r))
    try:
        pair,tid=validate(c,r)
        with db:
            db.execute("INSERT INTO reply VALUES(?,?,?,?,?,?)",(*key(c),tid,digest(r),raw))
        return pair
    except (ValueError,KeyError,TypeError,sqlite3.IntegrityError) as exc:
        with db:
            db.execute("INSERT INTO failure VALUES(?,?,?)",(now(),str(exc),raw))
        raise


def replay(db):
    societies=[Society(seed) for seed in SEEDS]
    histories=[[s.metrics()] for s in societies]
    saved={}
    count=db.execute("SELECT count(*) FROM reply").fetchone()[0]
    for s in societies:
        while s.t<ROUNDS:
            calls=s.calls()
            replies={}
            for i,tid,h,raw in db.execute("SELECT listener,tid,hash,raw FROM reply WHERE seed=? AND t=?",
                                           (s.seed,s.t+1)):
                if i not in range(N):
                    raise ValueError("unknown listener")
                r=json.loads(zlib.decompress(raw))
                ans,thread=validate(calls[i],r)
                if thread!=tid or digest(r)!=h:
                    raise ValueError("corrupt receipt")
                replies[i]=ans
                count-=1
            if len(replies)<N:
                for i,ans in replies.items():
                    saved[key(calls[i])]=ans
                break
            s.advance([replies[i] for i in range(N)])
            histories[s.seed].append(s.metrics())
    if count:
        raise ValueError("unexpected future or unassigned responses")
    return societies,histories,saved


def progress(histories,pending):
    rounds=[len(h)-1 for h in histories]
    return dict(verified=sum(rounds)*N+len(pending),target=TOTAL,complete_rounds=rounds,
                partial_replies=len(pending),complete=all(t==ROUNDS for t in rounds))


def output(folder,histories,pending):
    result=progress(histories,pending)
    result["latest"]=[h[-1] for h in histories]
    result["sustained_final_cycle"]=[int(all(r["consensus"] for r in h[-39:]))
        if len(h)==ROUNDS+1 else None for h in histories]
    with (HERE/"forecast.csv").open() as stream:
        reference={(r["variant"],int(r["layout"]),int(r["round"])):float(r["mean_majority"])
                   for r in csv.DictReader(stream) if r["layout"]!="average"}
    upto=min(result["complete_rounds"])//39
    result["common_cycles"]=upto
    result["cycle_endpoint_mae"]={}
    if upto:
        for variant in ("shared_zero","shared_shift","opinion_only","trust_only"):
            errors=[abs(h[t]["mean_majority"]-reference[variant,i,t])
                    for i,h in enumerate(histories) for t in range(39,39*upto+1,39)]
            result["cycle_endpoint_mae"][variant]=sum(errors)/len(errors)
    for name,data in (("metrics.json",histories),("progress.json",result)):
        tmp=folder/(name+".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False)+"\n")
        tmp.replace(folder/name)
    print(now(),progress(histories,pending),flush=True)


def collect(db,folder,jobs,until,dispatch=query):
    societies,histories,saved=replay(db)
    output(folder,histories,saved)
    warm=False
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while min(s.t for s in societies)<until:
            if (folder.parent/".pause").exists():
                print("Paused before next round")
                return
            rnd=min(s.t for s in societies)
            batches=[(s,s.calls()) for s in societies if s.t==rnd]
            todo=[c for _,calls in batches for c in calls if key(c) not in saved]
            # Try one real study call first. A missing service never fans out to 200 failures.
            if not warm and todo:
                c=todo.pop(0)
                saved[key(c)]=persist(db,c,dispatch(c))
                warm=True
            for attempt in range(3):
                if not todo:
                    break
                if attempt:
                    time.sleep(5*2**attempt)
                failed=[]
                tasks={pool.submit(dispatch,c):c for c in todo}
                for f in as_completed(tasks):
                    c=tasks[f]
                    r=f.result()
                    try:
                        saved[key(c)]=persist(db,c,r)
                    except ValueError:
                        failed.append(c)
                todo=failed
                if len(failed)>=jobs:
                    break
            if todo:
                output(folder,histories,saved)
                raise RuntimeError("Incomplete round. Inspect failed receipts and resume.")
            for s,calls in batches:
                s.advance([saved.pop(key(c)) for c in calls])
                histories[s.seed].append(s.metrics())
            output(folder,histories,saved)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","status","verify","plan"))
    p.add_argument("--jobs",type=int,choices=range(1,41),metavar="1..40",default=40)
    p.add_argument("--until",type=int,choices=range(1,ROUNDS+1),metavar="ROUND",default=ROUNDS)
    args=p.parse_args()
    if args.action=="plan":
        print(json.dumps(manifest(),indent=2))
        return
    if args.action=="run":
        LIVE.mkdir(exist_ok=True)
        with (LIVE/".lock").open("a") as lock,closing(open_db(LIVE,True)) as db:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            collect(db,LIVE,args.jobs,args.until)
        return
    if not (LIVE/"responses.sqlite3").exists():
        print("No population replies collected")
        return
    with closing(open_db(LIVE)) as db:
        if args.action=="verify":
            _,h,pending=replay(db)
            print(progress(h,pending))
        else:
            print("Saved responses",db.execute("SELECT count(*) FROM reply").fetchone()[0],"/",TOTAL)
            print("Failed attempts",db.execute("SELECT count(*) FROM failure").fetchone()[0])
            if (LIVE/"progress.json").exists():
                print(json.loads((LIVE/"progress.json").read_text())["complete_rounds"],"completed rounds")


if __name__=="__main__":
    main()
