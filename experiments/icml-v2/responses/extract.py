"""Select only anonymous Haiku rows needed for the scalar comparison."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
NAMES = tuple(f"large{i}" for i in range(5))


def table(rows, fields):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def subset(analysis):
    calibration = analysis / "calibration"
    with (calibration / "probes.csv").open() as source:
        probes = [r for r in csv.DictReader(source) if r["prompt"] == "nolabels"]
    assert len(probes) == 36 and all(int(r["relation"]) == 0 for r in probes)
    initial = {r["population"]: r["views"]
               for r in json.loads((calibration / "initial.json").read_text())
               if r["population"] in NAMES}
    assert set(initial) == set(NAMES)
    with gzip.open(calibration / "societies.csv.gz", "rt") as source:
        rows = [r for r in csv.DictReader(source) if r["population"] in NAMES]
    assert len(rows) == 39000
    assert all(r["prompt"] == "nolabels" and int(r["relation"]) == 0 for r in rows)
    fits = json.loads((analysis / "agreeableness" / "fits.json").read_text())
    return {
        "probes.csv": table(probes, ("issue", "u", "y", "history1", "history2")),
        "initial.json": (json.dumps(initial, separators=(",", ":")) + "\n").encode(),
        "societies.csv.gz": table(rows, ("population", "receiver", "speaker", "issue",
                                         "side", "before", "after")),
        "reference.json": (json.dumps(fits, indent=2) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Path to the ICML analysis directory")
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    data = subset(args.analysis)
    if not args.check:
        DATA.mkdir(exist_ok=True)
    for name, contents in data.items():
        path = DATA / name
        if args.check:
            actual = path.read_bytes()
            if path.suffix == ".gz":
                actual = gzip.decompress(actual)
            if actual != contents:
                raise ValueError(f"Archive differs in {name}")
        else:
            path.write_bytes(gzip.compress(contents, mtime=0)
                             if path.suffix == ".gz" else contents)
    print("Checked" if args.check else "Wrote", "36 probes and 39,000 exchanges.")


if __name__ == "__main__":
    main()
