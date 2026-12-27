# Shared shift and mean initial trust

This sweep maps the original vector Bayesian model over the shared update shift `a` and the mean initial raw trust `m`. It provides a theoretical comparison grid for interpreting fits from the unprompted experiment.

![Consensus and two-camp outcomes over mean initial trust and shared shift](phase.png)

Each initial directed-link raw distrust value is sampled as `mu = U[-1, 1] - m`. Therefore its distribution is uniform on `[-m - 1, -m + 1]`, and the mean initial trust is `-mean(mu) = m`. The horizontal axis is labeled mean initial trust. Positive values mean that agents initially trust strangers on average. The shared shift `a` is applied to both the opinion and trust updates. The grid includes `a = -0.25`, `a = 0`, and values through `1`.

The simulation uses 40 agents, five random unit issue vectors in 30 dimensions, the original Bayesian update kernel, identity initial covariance, unit initial variances, asynchronous random directed contacts, and 20 common seeds. Each cell starts from matched seed-level weights, issue vectors, and schedules. The two reported checkpoints are 10 and 500 exchanges per directed pair on average. This matches the time convention in the variance experiment.

Consensus means at least 36 of 40 agents vote on the same side of every issue. The uncertainty columns are pointwise 95% Wilson intervals across the 20 populations. Mean majority fraction is the average, across issues, of the larger vote share on either side. The polarization diagnostic counts exact two-camp endpoints where every agent has either the first agent's full five-issue vote pattern or its complement, and both patterns occur. Trust-partition match measures the fraction of directed links whose final raw distrust is negative exactly when the two agents share the first-issue vote. This last quantity is a descriptive proxy. The two-camp and 90% consensus indicators can overlap when the smaller camp contains at most four agents.

The CSV contains every grid cell and both horizons. The figure zooms in on the transition at low initial trust. The figure shows consensus probability in the upper row and exact two-camp frequency in the lower row. White contours interpolate the 50% consensus frequency. The Wilson intervals show finite-seed uncertainty. They do not cover uncertainty in the model, fitted parameters, or interpolation between grid points.

## Reproduction

Run from this directory with Python 3, NumPy, and Matplotlib installed. A C++ compiler is needed for the original kernel.

```sh
python3 -B sweep.py --workers 2
python3 -B plot.py
python3 -B check.py
```

The sweep writes `phase.csv`, and the plot script writes `phase.png` and `phase.pdf`. The seed range and axes are fixed in `sweep.py`. The kernel source remains in `../../channels/channels.cpp` and is compiled into a temporary directory for each run.

## Independent seed check for the joint effect

The 414-cell sweep suggested a pronounced joint effect near 0.2. After inspecting it, we chose the four combinations below and ran another 100 seeds, each held fixed across all four conditions. The same schedule, random initial opinions and directed prior draws are reused within a seed. At 500 exchanges per link on average, the risk difference for increasing both factors exceeds the sum of the single-factor differences by 70 percentage points. A paired bootstrap over 100 whole seeds gives a 95% interval of 60 to 79 points. The contrast is on the thresholded outcome. It does not imply that the two increments multiply or that there is a comparable interaction in language models.

| Initial trust | Shift | Consensus at 10 | Consensus at 500 | Unanimous at 500 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0.2 | 0 | 0 | 3 | 0 |
| 0 | 0.2 | 0 | 6 | 0 |
| 0.2 | 0.2 | 29 | 79 | 25 |

Of the 79 joint-condition consensus outcomes, 54 retain a small minority with the opposite vote on every issue. The numerical definition of consensus is important here. See [replicate.csv](replicate.csv). Reproduce with `python3 -B replicate.py`.
