# Two-parameter phase diagram and joint Haiku fits

The main one-parameter prediction and its tests are in `../onset`. This directory reproduces the group-bias extension.

Run the commands from this directory. With Python 3, NumPy and Matplotlib, the cached data are sufficient to regenerate the two figures.

```bash
python3 plot.py
```

The script writes the phase map with the opinion and trust vectors to ../../figures/phase.pdf and the isolated-update estimates to ../../figures/placement.pdf. Each cell represents one simulation of 40 agents on a five-issue agenda in 30 dimensions, after 780,000 interactions. Each ordered pair therefore interacts 500 times on average. The three channels are mean trust, opinion–trust alignment and trust–class alignment. Each is clipped to [0,1], multiplied by 0.65 and shifted by 0.35. The labels indicate representative regions. The dashed brackets mark the overlap between the two grids.

- `positive.npz` contains the positive quadrant of the original 201 × 201 simulation on [−1,1]². The retained 101 × 101 grid has spacing 0.01. The seed is 202611150 plus the row-major index on the original grid.
- `zoom.npz` contains 31 × 31 independent simulations around the Haiku estimates with spacing 0.02 in each direction. The seed is 202612170 plus the row-major index on this grid. The range is 0.72 to 1.32 in a and −0.30 to 0.30 in b.
- `phase_placement.json` records the full-precision behavioral fits and full-model results at those coordinates, as well as four reference points. Only the fitted locations appear as markers. The simulations at these locations use seeds 20261118 through 20261137 inclusive. Each pair of values gives the mean and population standard deviation across 20 seeds. The observable `agenda_consensus` is the mean across issues of the absolute population mean of the binary opinions. A value of one means unanimity on every issue.

The four data-201 files store the original N=40 opinion weights and directed signed trust matrices at (0,0), (0,0.8), (0.8,0) and (1,1). The number in each filename is the row-major index of its cell in the full grid. The plot script checks the trust statistics, zeroes self-trust, normalizes rows, then projects each matrix separately onto its two leading right singular vectors, without centering. It prints the fraction of squared length retained by each projection. Group A is red and group B is blue.

## Optional simulation checks

The simulations also require SciPy and a C++ compiler. The dynamics evolve opinion weights and covariances in the span of the five agenda vectors, restoring the conserved orthogonal component when computing observables. The group amplitude called `d` in `ednna` is the paper's b. The uniform shift a is added in `dynamics.py`.

```bash
c++ -O3 -shared -fPIC -o kernel.so kernel.cpp
python3 simulate.py check
python3 simulate.py zoom
python3 simulate.py positive
python3 plot.py
```

The check repeats all 80 simulations at the four fitted positions and compares the moments with the stored results. The two grid commands regenerate and overwrite their respective data files. The positive grid requires 10,201 simulations. Add `--workers 1` to a simulation command to run sequentially. As with other long stochastic trajectories, exact results can depend on the numerical libraries and compiler.
