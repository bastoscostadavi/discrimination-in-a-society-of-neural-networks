# Separate shifts for opinion and trust

We vary the agreement shift $a_w$ in the opinion mean and covariance updates independently of $a_\mu$ in the distrust mean and variance updates. Both channels continue to learn. Equal shifts recover the manuscript's original dynamics. We use $\hat a=0.7919643409896319$ from the original 36 unlabeled Haiku probes as a reference for both coordinates. The probes do not establish equality of the shifts.

In the [reduced dynamics](theory.md), changing $a_w$ at fixed $a_\mu$ changes the switching times but leaves every eventual vote unchanged. In the full vector model, the outcome can depend on both shifts. Consensus can mask changes in which side wins.

![Counts of societies at consensus at each combination of shifts](channels.png)

Each cell counts how many of 40 paired seeds reached at least 90% agreement on every issue at the indicated time. The shifts use discrete, unequally spaced values. The label .79 denotes $\hat a$. The [vector figure](channels.pdf) contains the same numbers.

## Full-model results

| Trust shift | Opinion shift | Consensus at 10 | At 500 | At 5,000 | Mean majority at 500 |
|---|---|---:|---:|---:|---:|
| 0.30 | 0 | 3/40 | 26/40 | 26/40 | 89.0% |
| 0.30 | $\hat a$ | 0/40 | 8/40 | 8/40 | 81.1% |
| $\hat a$ | 0 | 40/40 | 40/40 | 40/40 | 100% |
| $\hat a$ | $\hat a$ | 34/40 | 40/40 | 40/40 | 100% |

At $a_\mu=0.30$, raising $a_w$ from zero to $\hat a$ reduces the observed frequency of consensus by 45 percentage points at 500 exchanges per ordered pair on average. The paired 95% bootstrap interval is −62.5 to −27.5 points. At $a_\mu=\hat a$ both conditions are unanimous at 500, yet 32 of 200 issue winners reverse across the matched simulations (16%, interval 10.5–22%). These reversals affect 20 of 40 societies. Both contrasts persist at 5,000. These are finite-time observations. We chose these comparisons and the continuation after inspecting the grid.

The numerical experiment uses 40 agents, 5 random unit issues in 30 dimensions and symmetric priors. Each of 40 seeds (2026121700 through 2026121739) fixes the initial state, agenda and sequence of ordered pairs and issues across all 70 interventions. The message follows the current endogenous vote. All 2,800 trajectories run to 500 exchanges per ordered pair on average, with snapshots at 5, 10, 50 and 500. The longer experiment reruns the same prefixes for the four table cells and extends the 160 trajectories with fresh matched blocks of 500. Intervals use the 2.5th and 97.5th percentiles of 10,000 resamples of whole seed pairs, retaining all five issues. They describe seed variability for the selected contrasts only.

## Reproduction

Run these commands from this directory with Python, NumPy, SciPy, Matplotlib and a C++ compiler. The analysis is offline. Only the optional reference check uses files outside this directory.

```sh
python3 -B -m unittest -v test_channels
python3 -B flow.py --check
python3 -B summarize.py --check
python3 -B simulate.py --verify-seed 0
python3 -B simulate.py --long --verify-seed 1
# Optional in the original project
python3 -B summarize.py --check --reference
```

The direct test compares the compiled span update to independent 30-dimensional Python updates over 2,000 exchanges at each of four designs. The optional check reproduces all 3,200 overlapping majority and consensus records in the original channels table. The simulator uses an unchanged copy of the earlier onset kernel and the same random draws. It aborts on any safeguard activation, nonfinite state or nonpositive covariance at a checkpoint. Floating-point behavior can vary across compilers and linear algebra libraries.

To regenerate the tables, archives and figures, run the following commands. Each replaces only its own outputs.

```sh
python3 -B flow.py
python3 -B simulate.py --workers 4
python3 -B simulate.py --long --workers 4
python3 -B summarize.py
```

- [flow.csv](flow.csv) records the numerical checks of the reduced model. Each of five opinion shifts uses the same 98 cases, including 50 tied starts.
- [votes.npz](votes.npz) and [continued.npz](continued.npz) retain all vote signs. The function `read_votes(longer=False)` in [simulate.py](simulate.py) unpacks the axes in order of seed, opinion shift, trust shift, observation time, agent and issue. A one denotes a positive vote.
- [grid.csv](grid.csv) and [continuation.csv](continuation.csv) report independent seed counts and aggregate outcomes by cell. A reversal requires opposite strict majorities for the same seed and issue compared with the zero opinion shift.
- [paired.csv](paired.csv) gives paired frequency differences and reversal fractions in units of one, with pointwise intervals. If all pairs give identical values, the empirical interval is degenerate.
