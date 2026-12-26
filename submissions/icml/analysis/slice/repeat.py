"""Matched random seeds along the b=0 line. No language model calls."""
import csv
import json
import os
from pathlib import Path
import sys
for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
PHASE = ROOT.parent / "phase"
sys.path.insert(0, str(PHASE))
from dynamics import Run

def simulate():
    xhat = json.loads((PHASE / "phase_placement.json").read_text())["fitted: no labels"]["a"]
    values = [0., .1, .2, .25, .30, .35, .40, .45, .5, .60, .70, .8, xhat, 1., 1.2]
    times = (1, 5, 10, 25, 50, 100, 250, 500)
    with (ROOT / "replicates.csv").open("w",newline="") as out:
        w = csv.writer(out)
        w.writerow(["seed", "a", "exchanges_per_pair", "mean_majority", "min_majority", "mean_trust", "consensus"])
        for seed in range(2026121700, 2026121740):
            for a in values:
                run = Run(a, 0., seed)
                # Draw the full schedule once, so all checkpoints are prefixes of a phase-map run.
                steps = run.schedule(500 * 40 * 39)
                start = 0
                for t in times:
                    stop = 40 * 39 * t
                    run.evolve(stop - start, tuple(index[start:stop] for index in steps))
                    start = stop
                    votes = (run.w @ run.X.T >= 0).sum(axis=0)
                    majority = np.maximum(votes, 40 - votes) / 40
                    w.writerow([seed, a, t, majority.mean(), majority.min(),
                                run.metrics()['T_mu'], int(majority.min() >= .90)])
            out.flush()
if __name__ == "__main__":
    simulate()
