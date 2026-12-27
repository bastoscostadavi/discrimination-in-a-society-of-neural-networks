"""Follow-up checks for long-run drift and which shift changes the outcome."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import tempfile

from sweep import (A, HAT, HERE, LABELS, LUNA, N, P, PAPER, SD, SEEDS,
                   advance, fresh, load, model, np, priors)

I = list(SD).index(LUNA)
J = list(SD).index(PAPER)
LONG = [0., .275, .30, .325, HAT]
EXTEND = 40
SINGLE = [(aw,am) for a in (.3,HAT) for aw,am in [(a,0.),(0.,a)]]
ROWS = [0,I,J,len(LABELS)-1]
PATH = HERE/"checks.npz"


def run(seed, evolve):
    w0, unit, X, rng = model.initial(seed)
    init = priors(unit)
    counts = np.zeros(3, dtype=np.int64)
    block = model.schedule(rng)
    single = np.empty((len(ROWS), len(SINGLE), P), dtype=np.uint8)
    for i, row in enumerate(ROWS):
        for j, (aw, am) in enumerate(SINGLE):
            shifts = aw, np.full_like(unit,am)
            votes = advance(evolve, fresh(w0, init[row]), X, shifts, block, counts,
                            (seed,row,aw,am))
            single[i,j] = votes.sum(axis=0)
    if seed not in SEEDS[:EXTEND]:
        return single, None
    states = {(i,j):fresh(w0, init[row]) for i,row in enumerate((I,J)) for j in range(len(LONG))}
    out = np.empty((2,len(LONG),2,N,P), dtype=bool)
    for t in range(5):
        if t:
            block = model.schedule(rng)
        for (i,j), state in states.items():
            shifts = LONG[j], np.full_like(unit,LONG[j])
            votes = advance(evolve, state, X, shifts, block, counts, (seed,i,j,t))
            if t in (0,4):
                out[i,j,t//4] = votes
    return single, np.packbits(out, axis=-2, bitorder="little")


def compute(workers):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        evolve = model.compile_kernel(tmp)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            samples = []
            for data in pool.map(lambda seed:run(seed, evolve), SEEDS):
                samples.append(data)
                if len(samples)%10 == 0:
                    print(len(samples), "seeds checked", flush=True)
    single = np.stack([x[0] for x in samples])
    packed = np.stack([x[1] for x in samples[:EXTEND]])
    with PATH.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, single=single, packed=packed, shifts=SINGLE,
                            long_shifts=LONG, seeds=SEEDS, rows=ROWS, long_rows=[I,J])
    PATH.with_suffix(".part").replace(PATH)


def summarize():
    positive, original, _ = load()
    with np.load(PATH, allow_pickle=False) as f:
        for key, expected in dict(seeds=SEEDS, shifts=SINGLE, long_shifts=LONG,
                                  rows=ROWS, long_rows=[I,J]).items():
            np.testing.assert_array_equal(f[key], expected)
        single, packed = f["single"], f["packed"]
    assert single.shape == (len(SEEDS),len(ROWS),len(SINGLE),P)
    assert packed.shape == (EXTEND,2,len(LONG),2,N//8,P)
    votes = np.unpackbits(packed, axis=-2, bitorder="little")
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(["prior","a_w","a_mu","seeds","consensus_500","consensus_2500",
                     "gained","lost","votes_changed"])
    def ok(pos):
        return np.maximum(pos,N-pos).min(axis=-1) >= 36
    for i, row in enumerate((I,J)):
        for j, a in enumerate(LONG):
            np.testing.assert_array_equal(packed[:,i,j,0], original[:EXTEND,row,list(A).index(a)])
            before, after = ok(votes[:,i,j].sum(axis=-2)).T
            writer.writerow([LABELS[row],a,a,EXTEND,before.sum(),after.sum(),
                             (~before & after).sum(),(before & ~after).sum(),
                             (votes[:,i,j,0] != votes[:,i,j,1]).sum()])
    for i,row in enumerate(ROWS):
        for a in (.3,HAT):
            for aw,am in [(0.,0.),(a,0.),(0.,a),(a,a)]:
                if a==HAT and aw==am==0.:
                    continue
                pos = (positive[:,row,list(A).index(aw),-1] if aw==am
                       else single[:,i,SINGLE.index((aw,am))])
                writer.writerow([LABELS[row],aw,am,len(SEEDS),ok(pos).sum(),"","","",""])
    return data.getvalue()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=2)
    how=p.add_mutually_exclusive_group(required=True)
    how.add_argument("--run",action="store_true")
    how.add_argument("--summarize",action="store_true")
    how.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.run:
        compute(args.workers)
    else:
        csvpath=HERE/"checks.csv"
        if args.check:
            assert csvpath.read_text()==summarize()
            print("Reproduced interventions and checked 400 identical time-500 prefixes")
        else:
            csvpath.write_text(summarize())
