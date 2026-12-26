"""Check whether the fitted positive stranger trust alone can yield consensus."""
from repeat import PHASE, ROOT, Run, csv, json, np

def simulate():
    xhat = json.loads((PHASE / "phase_placement.json").read_text())["fitted: no labels"]["a"]
    with (ROOT / "trust.csv").open("w",newline="") as out:
        w = csv.writer(out)
        w.writerow(["seed","initial_h_mu","a","exchanges_per_pair","mean_majority","min_majority","mean_trust","consensus"])
        for seed in range(2026121700, 2026121740):
            for h in [-3., -.25]:
                for a in [0., xhat]:
                    run = Run(a, 0., seed)
                    run.mu[:] = h * np.sqrt(1. + run.V)
                    steps = run.schedule(500 * 40 * 39)
                    start = 0
                    for t in (5,10,500):
                        stop = 40 * 39 * t
                        run.evolve(stop - start, tuple(index[start:stop] for index in steps))
                        start = stop
                        votes = (run.w @ run.X.T >= 0).sum(axis=0)
                        majority = np.maximum(votes, 40 - votes) / 40
                        w.writerow([seed,h,a,t,majority.mean(),majority.min(),
                                    run.metrics()['T_mu'], int(majority.min() >= .90)])
            out.flush()
if __name__ == "__main__":
    simulate()
