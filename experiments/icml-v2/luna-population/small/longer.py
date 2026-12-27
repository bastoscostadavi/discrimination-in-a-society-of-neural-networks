"""Optional extension of the exact same society from 105 to 175 rounds."""
import argparse
from contextlib import closing
import csv
import fcntl
import hashlib
import io

import run as base
from run import HERE, DATA, N, PERIOD, c, forecasts

LIMIT=175
EXTRA=HERE/"extension"
PREFIX=base.ROUNDS
assert PREFIX==105 and LIMIT%PERIOD==0


def table():
    out=io.StringIO()
    w=csv.writer(out,lineterminator="\n")
    w.writerow(["shift","round","majority","consensus","garden","trains","notebooks","museums","meetings"])
    for a,trace in forecasts(N,LIMIT//PERIOD).items():
        for t,row in enumerate(trace):
            maj=row[:,0].max(axis=-1)/N
            w.writerow([a,t,round(float(maj.mean()),6),int(maj.min()>=.9),*maj])
    return out.getvalue()


def check_prefix(db):
    # The first 105 rounds are immutable. Validate using the existing design.
    base.configure()
    states,hist,partial=c.replay(db)
    if states[0].t!=PREFIX or partial:
        raise RuntimeError("Incomplete 105-round prefix")
    return hist[0]


def configure_extension(old):
    # Archive a frozen copy of the original receipts. No model requests for the prefix.
    h=check_prefix(old)
    rows=old.execute("SELECT seed,t,listener,tid,hash,raw FROM reply ORDER BY t,listener").fetchall()
    if len(rows)!=N*PREFIX:
        raise ValueError("unexpected receipt count")
    spec=base.spec()
    spec.update(protocol="eight-agent-extension-v1",rounds=LIMIT,target=N*LIMIT,
                prefix_hash=c.digest([r[4] for r in rows]))
    spec["sources"]["longer.py"]=hashlib.sha256((HERE/"longer.py").read_bytes()).hexdigest()
    base.CYCLES=LIMIT//PERIOD
    base.ROUNDS=LIMIT
    base.HERE=EXTRA
    base.configure()
    c.manifest=lambda:spec
    return rows,h


def check_copy(db,rows,h):
    actual=db.execute("SELECT hash FROM reply WHERE t<=? ORDER BY t,listener",(PREFIX,)).fetchall()
    if [r[0] for r in actual]!=[r[4] for r in rows]:
        raise ValueError("prefix mismatch")
    _,hist,partial=c.replay(db)
    if hist[0][:PREFIX+1]!=h:
        raise ValueError("state replay mismatch")
    return hist,partial


def execute(action):
    if (EXTRA/"forecast.csv").read_text()!=table():
        raise ValueError("extension forecast mismatch")
    if base.expected()!=(HERE/"forecast.csv").read_text():
        raise ValueError("prefix forecast mismatch")
    if action=="check":
        print("Forecast tables verified.")
        return
    base.configure()
    if action=="verify":
        if not (DATA/"responses.sqlite3").is_file():
            print("No live calls yet.")
            return
        with closing(c.open_db(DATA)) as db:
            _,hist,pending=c.replay(db)
            print(c.progress(hist,pending))
            if not (EXTRA/"live"/"responses.sqlite3").exists():
                return
            rows,h=configure_extension(db)
        with closing(c.open_db(EXTRA/"live")) as db:
            hist,partial=check_copy(db,rows,h)
            print(c.progress(hist,partial))
            print(base.summary(hist[0]))
        return
    DATA.mkdir(exist_ok=True,parents=True)
    with (DATA/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with closing(c.open_db(DATA,True)) as db:
            c.collect(db,DATA,N,PREFIX)
            if (HERE/".pause").exists():
                return
            rows,h=configure_extension(db)
        with closing(c.open_db(EXTRA/"live",True)) as db:
            with db:
                db.executemany("INSERT OR IGNORE INTO reply VALUES(?,?,?,?,?,?)",rows)
            check_copy(db,rows,h)
            c.collect(db,EXTRA/"live",N,LIMIT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","verify","check"))
    execute(p.parse_args().action)
