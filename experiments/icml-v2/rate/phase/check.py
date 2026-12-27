"""Check the phase grid, interval bounds, and figure artifacts."""
import csv
from pathlib import Path
import numpy as np
import sweep

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "phase.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = len(sweep.MEAN_TRUST) * len(sweep.SHIFT) * len(sweep.TIMES)
    assert len(rows) == expected, (len(rows), expected)
    assert np.allclose(sorted({float(r["mean_initial_trust"]) for r in rows}), sweep.MEAN_TRUST)
    assert np.allclose(sorted({float(r["shared_shift_a"]) for r in rows}), sweep.SHIFT)
    assert {int(r["exchanges_per_directed_pair"]) for r in rows} == set(sweep.TIMES)
    assert {int(r["seeds"]) for r in rows} == {len(sweep.SEEDS)}
    for row in rows:
        n, k = int(row["seeds"]), int(row["consensus_count"])
        p, lo, hi = (float(row[key]) for key in
                     ("consensus_fraction", "wilson95_low", "wilson95_high"))
        assert 0 <= k <= n and np.isclose(p, k/n)
        assert 0 <= lo <= p <= hi <= 1
        assert 0 <= int(row["exact_two_camp_count"]) <= n
        assert 0 <= float(row["mean_majority_fraction"]) <= 1
        assert 0 <= float(row["mean_trust_partition_match"]) <= 1
    assert (HERE / "phase.png").is_file() and (HERE / "phase.pdf").is_file()
    print(f"Checked {len(rows)} cells, {len(sweep.SEEDS)} seeds per cell, and both figures")


if __name__ == "__main__":
    main()
