"""Assemble anonymized rating sequences for conditional and autonomous tests."""
from pathlib import Path
import json
import sqlite3
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def extract():
    """Requires the two original Luna archives. No session data are exported."""
    runs = BASE.parents[1] / "llm-population/runs"
    with np.load(BASE / "populations/observations.npz") as h:
        initial = h["starts"].astype(int)
        speaker, issue = h["speaker"], h["issue"]
    values = np.full((3, 5, 390, 40), -1, dtype=np.int16)
    for seed, start in enumerate(initial):
        old = runs / f"luna-n40-c5-nolabels-s{seed}/records.jsonl"
        new = runs / f"luna-n40-c500-nolabels-s{seed}/archive.sqlite3"
        with old.open() as f:
            records = list(map(json.loads, f))
        db = sqlite3.connect(new.as_uri() + "?mode=ro", uri=True)
        try:
            for (blob,) in db.execute("SELECT records FROM rounds ORDER BY round"):
                records.extend(json.loads(zlib.decompress(blob)))
        finally:
            db.close()
        assert len(records) == 390*40
        current = start.copy()
        for t in range(390):
            for d in records[40*t:40*(t+1)]:
                i, j, p = d["r"], d["e"], d["p"]
                assert d["round"] == t and values[0,seed,t,i] == -1
                assert current[i,p] == d["view_before"]
                assert d["side"] == (1 if current[j,p] >= 50 else -1)
                values[:,seed,t,i] = j, p, d["view_after"]
            current[np.arange(40), values[1,seed,t]] = values[2,seed,t]
    assert (values >= 0).all()
    np.testing.assert_array_equal(values[0,:,:195], speaker)
    np.testing.assert_array_equal(values[1,:,:195], issue)
    # Common schedule is already available in the Haiku archive.
    return dict(after=values[2].astype('u1'), speaker=values[0,:,195:].astype('u1'),
                issue=values[1,:,195:].astype('u1'))


def panel(name):
    """Return initial ratings, speakers, topics, next ratings for unprompted societies."""
    with np.load(BASE / "populations/observations.npz") as h:
        x,e,p,y = (h[k].astype(int) for k in ("starts","speaker","issue","after"))
    if name == "luna":
        with np.load(HERE / "luna.npz") as l:
            y = l["after"].astype(int)
            e = np.concatenate([e, l["speaker"]], axis=1)
            p = np.concatenate([p, l["issue"]], axis=1)
    else:
        assert name == "haiku"
    return x,e,p,y


def observations(data):
    """Support, in points, for the side of the actual message, before and after."""
    x,e,p,y = data
    m, nt, n = e.shape
    assert p.shape == e.shape == y.shape and nt % (n-1) == 0
    assert np.all((0 <= y) & (y <= 100))
    s, i = np.arange(m)[:,None], np.arange(n)
    assert np.array_equal(e[s[:,None],np.arange(nt)[None,:,None],e],np.broadcast_to(i,e.shape))
    for part in np.split(e,nt//(n-1),axis=1):
        assert (np.diff(np.sort(part,axis=1),axis=1)>0).all() and (part!=i).all()
    current = x.copy()
    before, after, majority = np.empty_like(y), np.empty_like(y), np.empty((m,nt,5))
    for t in range(nt):
        side = np.where(current[s,e[:,t],p[:,t]] >= 50,1,-1)
        before[:,t] = 50 + side*(current[s,i,p[:,t]]-50)
        after[:,t] = 50 + side*(y[:,t]-50)
        current[s,i,p[:,t]] = y[:,t]
        majority[:,t] = np.maximum((current>50).sum(1),(current<50).sum(1))/n
    return before,after,majority


if __name__ == "__main__":
    archive = extract()
    if "--check" in sys.argv:
        with np.load(HERE/"luna.npz") as saved:
            for k,v in archive.items():
                np.testing.assert_array_equal(saved[k], v)
    else:
        np.savez_compressed(HERE/"luna.npz", **archive)
    for label in ("haiku", "luna"):
        a,b,maj = observations(panel(label))
        print(label,a.shape,a.size,maj[:,38].mean(),maj[:,-1].mean())
