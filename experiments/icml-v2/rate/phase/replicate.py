"""Fresh matched seeds for a 2 x 2 contrast selected after viewing phase.csv."""
import csv
from concurrent.futures import ThreadPoolExecutor
import tempfile
import numpy as np
import sweep


def run():
    sweep.MEAN_TRUST = sweep.SHIFT = [0., .2]
    seeds = range(2026129300, 2026129400)
    assert not set(seeds).intersection(sweep.SEEDS)
    with tempfile.TemporaryDirectory() as tmp:
        kernel = sweep.model.compile_kernel(tmp)
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda s:sweep.simulate_seed(s,kernel),seeds))
    assert len(results)==100 and all(len(rows)==8 for rows in results)
    with (sweep.HERE/"replicate.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","mean_trust","a","time","consensus","majority","two_patterns","partition_match"])
        for s,rows in zip(seeds,results):
            for row in rows:
                writer.writerow([s,*row])
    c=np.array([[r[3] for r in rows] for rows in results])
    for r,n in zip(results[0],c.sum(axis=0)):
        print(*r[:3],n)
    diff=c[:,7]-c[:,5]-c[:,3]+c[:,1]
    rng=np.random.default_rng(372)
    print("Interaction in percentage points, with paired bootstrap interval:",
          100*diff.mean(),np.percentile(rng.choice(diff,(10000,100)).sum(axis=1),[2.5,97.5]))


if __name__=="__main__":
    run()
