"""Check the portable ICML v2 experiment archives without contacting an LLM."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STEPS = {
    "channels": [
        "-m unittest -v test_channels",
        "flow.py --check",
        "summarize.py --check",
        "simulate.py --verify-seed 0",
        "simulate.py --long --verify-seed 1",
    ],
    "responses": ["-m unittest -v", "run.py --check"],
    "history": ["-m unittest -v", "history.py --check"],
    "populations": ["checks.py", "compare.py --check"],
    "initial-trust": ["-m unittest -v test_calibration", "archive.py --check", "forecast.py --check"],
    "initial-trust/luna": ["analyze.py --check", "shift.py --check"],
    "variance": ["-m unittest -v test_variance", "first.py --check", "analyze.py --check",
                 "robustness.py --check", "sweep.py --verify-seed 0"],
    "variance/matched": ["phase.py --check", "extend.py --check"],
    "luna-population/small/results": ["analyze.py --check"],
    "cross-topic": ["verify.py", "study.py check"],
}


def main():
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, MPLCONFIGDIR=cache, OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        for module, commands in STEPS.items():
            for command in commands:
                print(f"\n[{module}] {command}", flush=True)
                subprocess.run([sys.executable, "-B", *command.split()],
                               cwd=ROOT / module, env=env, check=True)
    print("\nAll offline checks passed. The checks replay archived Luna responses "
          "and test the Haiku calibration runner with synthetic replies. No live calls were made.")


if __name__ == "__main__":
    main()
