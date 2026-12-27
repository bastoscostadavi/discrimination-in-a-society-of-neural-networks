# Does consensus require a broad distribution of initial trust?

**No. Even if every agent starts neutral toward every stranger, the model moves from two opposing camps to consensus as the shared shift increases.** Reducing the spread changes the timing of agreement and shifts the late crossover slightly. The difference matters most near a = 0.30.

These are simulations of the opinion model. The Luna calibration supplies a scale for the initial conditions. The study contains no new language-model responses.

![At 10 exchanges per pair the consensus boundary rises with initial dispersion. At 500 it slopes slightly downward.](phase.png)

The orange curve is the first shift at which half the simulated populations meet the consensus criterion. Time is the average number of exchanges per directed pair. The dotted lines indicate the fitted Luna spread and the paper's spread under **uniform** priors. The separate two-record conditions appear in the table. [Vector figure](phase.pdf)

## The crossover depends on when we measure it

We ran 40,500 trajectories across 27 common shifts, 13 zero-mean uniform distributions and two additional priors, with 100 matched seeds per cell. The shared shift a applies to both the opinion and trust updates. A society meets the criterion if at least 36 of 40 agents agree on each of five issues. The table reports the interpolated shift where the frequency reaches 50%, with a 95% paired-seed bootstrap interval for the final column.

| Initial raw distrust | SD | At 10 | At 50 | At 500 (95% interval) |
|---|---:|---:|---:|---:|
| Identical zero | 0 | 0.395 | 0.306 | 0.305 [0.293, 0.316] |
| Uniform at the Luna spread | 0.059 | 0.404 | 0.307 | 0.304 [0.293, 0.317] |
| Uniform at the alternative fitted spread | 0.378 | 0.435 | 0.296 | 0.295 [0.279, 0.309] |
| Original uniform [−1, 1] | 0.577 | 0.472 | 0.292 | 0.285 [0.272, 0.300] |
| Wider uniform | 1.000 | 0.726 | 0.270 | 0.250 [0.236, 0.271] |
| Two records centered at zero | 0.059 | 0.398 | 0.306 | 0.304 [0.292, 0.314] |
| Two records with mean +0.019 | 0.059 | 0.425 | 0.320 | 0.317 [0.307, 0.330] |

**The direction reverses over time.** Relative to the paper's uniform prior, the narrow uniform prior lowers the midpoint by 0.068 at time 10 (paired interval −0.097 to −0.042). It raises the midpoint by 0.019 at time 500 (0.005 to 0.034). At a = 0.45 and time 10, consensus occurred in 69 versus 43 of 100 populations. At a = 0.30 and time 500, the counts were 47 versus 60. In 400 selected continuations to time 2,500, no society changed consensus status between the two endpoints. Only 17 of 80,000 individual issue votes differed between these endpoints.

![The late consensus curves for narrow and broad priors are close, with a modest separation near the midpoint.](transition.png)

[Vector figure](transition.pdf) · [Full grid](grid.csv) · [Midpoints](boundary.csv) · [Paired contrasts](paired.csv)

Three checks qualify the result.

- **Shape and residual mean.** At time 500, replacing a narrow uniform by the centered two-record mixture changes the midpoint by −0.0007 (−0.0063 to +0.0046). Restoring its small residual distrust raises the midpoint by 0.0133 (0.0082 to 0.0199). The fitted mixture reaches consensus in 35 of 100 populations at a = 0.30. The centered mixture reaches it in 47.
- **Unanimity.** Requiring 40 of 40 on every issue gives midpoints 0.409 and 0.407 for the narrow and original uniform priors. The paired difference is +0.002 (−0.025 to +0.024). The modest difference at the 90% criterion need not apply to stricter endpoints.
- **Short observation windows.** At time 5 no grid point reaches 50% consensus. At time 10 the response can turn over at large shifts. At the narrow uniform spread, 99 populations meet the criterion at a = 0.792, 77 at 1.5 and none at 2.237. All three conditions reach 100 of 100 at time 500. The phase figure zooms in on 0 through 1.2. The full grid includes the larger shifts. These are finite-time crossovers for 40 agents.

## Which update produces consensus?

At zero shift, every one of the 100 runs at each of the zero, narrow and original uniform spreads forms two exact opposing camps by time 500. At the 0.792 reference shift all 100 reach consensus at each spread. A separate intervention applies the shift to just one of the two learning rules, while both opinion and trust still update.

| Condition at time 500 | Narrow uniform | Original uniform | Fitted two records |
|---|---:|---:|---:|
| Neither shift | 0/100 | 0/100 | 0/100 |
| Opinion shift only | 0/100 | 0/100 | 0/100 |
| Trust shift only | 100/100 | 100/100 | 100/100 |
| Both shifts | 100/100 | 100/100 | 100/100 |

The trust shift alone suffices in these simulations. Near the transition, both channels matter. For example, with the narrow uniform prior and a trust shift of 0.30, adding the same opinion shift takes the consensus count from 37 to 47. These interventions make no assumption that a Luna trust shift has been measured.

## Why the transition survives at zero initial spread

Dispersion across the initial values of distrust and uncertainty about an individual speaker play different roles. At σ = 0 every link has μ = 0. Every listener still has V = 1. The opinion update on first contact is zero, but the trust update generally is nonzero.

Write h for the receiver's pre-shift agreement field. At μ = 0 the evidence is 1/2. Substituting into the trust update gives

$$
\mu^+ = \frac{1-2\Phi(h+a_\mu)}{\sqrt{\pi}}.
$$

For two untouched agents, the receiver has a standard Gaussian opinion vector independent of the incoming sign. Thus $h \sim \mathcal N(0,1/2)$ and

$$
\mathbb E[\mu^+] = \frac{1-2\Phi(a_\mu/\sqrt{3/2})}{\sqrt{\pi}}.
$$

At zero shift, the mean remains zero and $\operatorname{Var}(\mu^+) = 2\arcsin(1/3)/\pi^2$. To see this, square the conditional expectation $1-2\Phi(h)$ using two independent standard normal draws $Z_1,Z_2$. The expected product of the signs of $Z_1-h$ and $Z_2-h$ is the Gaussian sign correlation $(2/\pi)\arcsin(1/3)$, since the shared term h induces correlation 1/3. The sign formula also follows by taking the angular fraction on which the two projections of an isotropic Gaussian have opposite signs.

Even starting from identical links, the SD after one exchange is **0.262** at zero shift. At the reference trust shift of 0.792 the mean becomes **−0.272**, toward trust, and the SD is **0.219**. Starting with the narrow uniform prior instead gives −0.272 and 0.225. [Gaussian and uniform quadrature](first.csv) checks both closed forms and the finite-spread cases. This is an ensemble of fresh pairs. A later first meeting can involve listeners whose opinions have already changed.

The calculation explains how the system can generate its own variation. It does not predict the numerical crossover. Trust can first affect a listener's vote through that link when the speaker returns. For this reason, a one-message experiment cannot distinguish an active trust shift from a frozen assessment using opinion changes alone.

## What this suggests for the next experiment

The [matched schedules](matched/README.md) use the five observed layouts, orthogonal issues and synchronized exchanges. One pass of 39 rounds gives every listener one message from each other agent. At 195 rounds, five exchanges per directed pair, none of the uniform or two-record conditions tested reached the all-issue criterion. Mean majorities still separated the conditions.

After inspecting that result we repeated the 195-round schedule, retaining every state variable. With the fitted two-record prior and a common shift of 0.792, consensus rose from 0/200 at round 195 to 198/200 at 390 and 200/200 at 585. Under zero shift it remained 0/200 at all three checkpoints. These draws are nested in five layouts. The longer schedules are extrapolations under the model. An informative Luna experiment could measure continuous majority growth through 195 rounds and assess consensus again at 390 and 585. A separate paired test on returning speakers can probe the trust mechanism at much lower cost.

## Reproduction and data

Use Python 3.10+, NumPy, SciPy, Matplotlib and a C++ compiler. Run from this directory. These commands check the tables, replay one complete seed and reproduce the shorter matched experiments.

```sh
python3 -B -m unittest -v test_variance
python3 -B first.py --check
python3 -B analyze.py --check
python3 -B robustness.py --check
python3 -B sweep.py --verify-seed 0
python3 -B matched/phase.py --check
python3 -B matched/extend.py --check
```

To regenerate the random-direction experiment and both figures, use the commands below. The two simulation commands overwrite their respective archives. See the [matched experiment](matched/README.md) for separate regeneration commands.

```sh
python3 -B sweep.py --workers 7
python3 -B robustness.py --run --workers 2
python3 -B robustness.py --summarize
python3 -B first.py
python3 -B analyze.py
python3 -B plot.py
```

- [DESIGN.md](DESIGN.md) describes the main grid. [sweep.py](sweep.py) reuses the [compiled model](../channels/channels.cpp) without modifying its update rules. It checks the numerical safeguards, finite values and positive covariance at each checkpoint.
- [outcomes.npz](outcomes.npz) stores the seed, prior and shift axes. The positive vote counts append time and issue axes. Packed endpoint votes append the packed agent and issue axes, with little-endian bit order. The final trust array counts negative raw distrust entries and signs matching the first-issue partition, excluding self-links. [analyze.py](analyze.py) checks all common grid points against the original 40 seeds, including every final vote.
- [grid.csv](grid.csv) gives frequencies, pointwise Wilson intervals, unanimity and majority fractions. At time 500 it also records exact two-camp counts and the average fraction of trusted links. For the camp diagnostic every agent must share or invert a common vote pattern, the smaller camp must have at least five members, and all 1,560 directed trust signs must match the partition. Some nonconsensus states satisfy neither strict category.
- [boundary.csv](boundary.csv) and [paired.csv](paired.csv) use the first upward crossing of 50% by linear interpolation. We jointly resample 100 whole seeds 10,000 times using the same indices across all conditions. Intervals are pointwise percentile intervals for the finite grid. Missing crossings stay blank and the tables report the number of valid resamples. Intervals exclude uncertainty in the initial Luna estimates, grid interpolation and the model itself.
- [checks.npz](checks.npz) and [checks.csv](checks.csv) store the additional single-shift controls and selected longer trajectories. The 400 long trajectories duplicate the corresponding prefixes of the main grid. We chose these checks after seeing early results. The two studies use the same seeds.
