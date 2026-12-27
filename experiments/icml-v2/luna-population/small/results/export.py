"""Validate the two private CLI archives, then export only the public trial fields."""
import argparse
from contextlib import closing
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import longer as study


def export():
    c = study.c
    study.base.configure()
    with closing(c.open_db(study.DATA)) as db:
        rows, hist = study.configure_extension(db)
        failures = db.execute("SELECT COUNT(*) FROM failure").fetchone()[0]
    with closing(c.open_db(study.EXTRA / "live")) as db:
        verified, pending = study.check_copy(db, rows, hist)
        if pending or len(verified[0]) != study.LIMIT + 1:
            raise RuntimeError("incomplete collection")
        failures += db.execute("SELECT COUNT(*) FROM failure").fetchone()[0]
        results = io.StringIO()
        writer = csv.writer(results, lineterminator="\n")
        writer.writerow(["round","listener","view","trust"])
        started, ended = [], []
        for t, i, raw in db.execute("SELECT t,listener,raw FROM reply ORDER BY t,listener"):
            rec = json.loads(zlib.decompress(raw))
            (v, trust), _ = c.validate(rec["call"], rec)
            writer.writerow([t,i,v,trust])
            started.append(datetime.fromisoformat(rec["started"]))
            ended.append(datetime.fromisoformat(rec["ended"]))
    print(len(ended), "accepted,", failures, "failed. Elapsed", max(ended)-min(started))
    return results.getvalue()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=export()
    path=HERE/"responses.csv"
    if args.check:
        assert path.read_text()==data
    else:
        path.write_text(data)
