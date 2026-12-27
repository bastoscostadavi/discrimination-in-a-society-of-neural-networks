"""Check each separately estimated (a, m) on the unit-rate reference model."""
import csv
import tempfile
from concurrent.futures import ThreadPoolExecutor

from simulate_map import HERE, KEYS, SEEDS, evolve, initial, model, stats


def run(kernel):
    with (HERE.parent / 'sensitivity.csv').open() as source:
        fits = [r for r in csv.DictReader(source) if r['case'].startswith('layout_')]
    assert len(fits) == 10

    def simulate(seed):
        start = initial(seed)
        rows = []
        for fit in fits:
            a, m = float(fit['a']), float(fit['mean_trust'])
            # Hold the gain at one, just as in Fig. 1. Use the exact coordinates,
            # including estimates outside the plotted grid, without clipping.
            time, fields = list(evolve(kernel, start, a, m))[-1]
            values = [round(float(x), 9) for x in stats(*fields)]
            rows.append([fit['model'], fit['case'], a, m, seed, time, *values])
        return rows

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(simulate, SEEDS))
    with (HERE / 'population_fits.csv').open('w', newline='') as dest:
        writer = csv.writer(dest, lineterminator='\n')
        writer.writerow(['model', 'case', 'a', 'm', 'seed', 't', *KEYS])
        for rows in records:
            writer.writerows(rows)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(model.compile_kernel(tmp))
