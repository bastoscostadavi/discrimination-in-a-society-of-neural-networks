# Initial trust and perceived agreement in unprompted LLM societies

We fit the Bayesian model to individual opinion changes, fix its parameters, then predict agreement on held-out schedules. Both fits place the populations in the consensus region. All four held-out populations move toward consensus. The model underestimates early convergence in Haiku and final agreement in Luna.

The [main figures and order parameters](atlas/) use these fits for the revised manuscript. The earlier overview below shows the threshold frequencies and majority shares for comparison.

![The theoretical phase diagram and held-out LLM trajectories](overview.png)

Panels (b) and (c) use only the [observations and forecasts from individual ratings](curves.csv). Each restricted model refits the remaining parameters to individual responses. The direct fits to majority curves appear in the appendix comparison below.

In panel (a), the horizontal coordinate is mean initial trust `m = −E[μ(0)]`. The manuscript uses μ for **distrust**. The raw directed prior is a uniform draw on [−1,1] minus m. Its width stays fixed. A positive m represents trust and may exceed one. The vertical coordinate a shifts perceived agreement in both the opinion and the trust update. See the [manuscript](../../../submissions/icml-v2/main.pdf), Figure 1 and Appendix B.

## Initial trust and agreeableness in the reference model

In the [random-agenda sweep](phase/), 8,280 populations cover 414 cells at the original response rate. We chose a contrast near the transition after viewing that sweep and evaluated it on 100 fresh seeds shared across conditions. At 500 exchanges per directed pair on average, raising initial trust alone to 0.2 yields consensus in 3 populations, raising a alone to 0.2 yields 6, and raising both yields 79. The baseline yields none. Consensus requires 36 of 40 votes on the same side of each of five issues. Only 25 of the 79 are unanimous.

## Microscopic fits for Haiku and Luna

We used the original five unprompted layouts for each LLM, with 40 agents, five issues, 39,000 Haiku and 78,000 Luna responses. No prompted trust intervention, reported trust, assigned reliability, or new model call enters this analysis. We infer initial trust behaviorally. An opinion change can also reflect shared preferences or the argument's content. These estimates describe an effective model.

| Fit to individual ratings | a | m | λ | Held-out RMSE at a=0 | Held-out RMSE with a free |
|---|---:|---:|---:|---:|---:|
| Haiku | 0.837 | 1.373 | 2.938 | 3.970 | 3.897 |
| Luna | 0.675 | 1.875 | 0.422 | 1.453 | 1.448 |

The same response gain λ multiplies the changes in both latent means. The two uncertainty updates run once per exchange. This convention preserves the original model at λ=1. It changes the dynamics and need not be equivalent to rescaling elapsed time. The held-out rating improvement is small, especially in Luna. Under absolute rather than squared rating loss at evaluation, the Luna error increases from 0.697 to 0.725. Fixing λ to one gives a=−0.221 for Haiku and +1.540 for Luna. Refitting each layout separately on two cycles gives positive a in all ten layouts. Freezing speaker trust gives nearly the same held-out errors as the unrestricted model.

![Rate-specific consensus probabilities and held-out forecasts](placement.png)

**Individual updates.** The fit uses layouts 0–2 through the second cycle (78 rounds, 9,360 responses per model), then evaluates all rounds of layouts 3 and 4. Earlier work has already inspected these populations. The split is retrospective. The rating predictor inserts the listener's actual support for the speaker's side, clipped to [0.005,0.995] in probability units, as a normal quantile. It propagates directed distrust and both uncertainty terms under each sampled prior. Issues are orthogonal, as required for this protocol. Predictions average over 12 stratified midpoint assignments per link in training and 48 in testing. The draws integrate over initial heterogeneity without inferring a posterior over initial draws for each pair. We minimize squared error with multiple starts. Bounds are [−1.5,2.5] for a, [−1,4] for m and [0,4] for λ. See [fits](fit.csv), [test scores](test.csv) and [sensitivity](sensitivity.csv).

**Autonomous dynamics.** From the initial ratings we let agents generate all subsequent statements on the actual schedules. Each forecast averages over 256 independent prior draws per held-out layout. The [matched map](matched.csv) uses 24 of these per layout per cell, fixing that LLM's fitted λ and horizon. The two schedules per LLM are the units of empirical replication. The many simulations quantify prior uncertainty only. These maps differ from the random-issue theory sweep in geometry, schedules, initial opinions, rates and horizon. The two-factor rating fit predicts final majority shares of 100% for Haiku and 70.1% for Luna, versus 100% and 88.75% observed on these layouts. See [rollouts](rollouts.csv) and [paths](curves.csv). Rules named remove_shift and remove_trust zero the corresponding parameter while retaining the other two, whereas the restricted fits below reestimate every free parameter.

**Where dissent survives.** The [issue-level forecasts](issues.csv) use the same fixed rating parameters and exactly the same initial draws as Figure 5. The two held-out Luna populations both reach unanimity on trains. The model predicts a 58.0% average majority for trains and 76.9% for gardens. Gardens actually have the smallest majority at 66.25%. Each forecast uses the side of the argument, with no input about the content.

## Direct fits to collective trajectories in Appendix B

![Profiled error in predicting training majority curves](profile.png)

| Free parameters beyond λ | Haiku held-out trajectory error (pp) | Luna held-out trajectory error (pp) |
|---|---:|---:|
| Neither | 41.13 | 26.89 |
| Shift alone | 14.40 | 10.94 |
| Initial trust alone | 1.52 | 9.73 |
| Both | 1.76 | 7.59 |

We fit the mean majority at every round of the three training layouts. The error is the average absolute difference in percentage points across layouts and rounds after averaging the simulated majority over prior draws. Each cell of the [profile](profile.csv) minimizes over λ. The color gives excess error above the best training grid point, with the 0.5-point contour marked in red. This tolerance illustrates sensitivity. It is not a confidence region. We search 15 × 17 × 23 parameter triples, using 12 prior draws per layout, rescoring five finalists per model restriction with 96 draws and testing the selected rule with 256. The training window differs from the two-cycle rating fit. See [aggregate fits](aggregate.csv) and [forecasts](aggregate_curves.csv).

The best grid triples (a,m,λ) are (0.5,4,2) for Haiku and (−1,1.5,0.45) for Luna. Both touch a search boundary. In a [wider search](edges.csv), Haiku at m=6 gives nearly identical training errors for a=0 and −0.25. Luna improves further at a=−2. The collective curves do not establish a positive shift. The high-trust region includes many nearly equivalent parameter choices, so these coordinates should not be treated as precise internal properties of the LLMs.

## Reproduction

Use Python 3.10+, NumPy, SciPy, Matplotlib and a C++17 compiler. Run from this directory. All steps are offline. The first command checks the archived scores, original model equivalence and an independent NumPy implementation of the conditional and autonomous kernels. The later commands regenerate analyses.

```sh
python3 -B check.py
python3 -B fit.py
python3 -B forecast.py
python3 -B issues.py
python3 -B issues.py --check
python3 -B sensitivity.py
python3 -B aggregate.py
python3 -B edges.py
(cd phase && python3 -B sweep.py && python3 -B replicate.py && python3 -B plot.py && python3 -B check.py)
python3 -B plot.py
python3 -B overview.py
python3 -B check.py
```

The portable data consist of [Luna ratings and continuation schedules](luna.npz) and the [matched Haiku archive](../populations/observations.npz). In the original working copy, `python3 -B data.py --check` also verifies extraction from the first five Luna cycles in records.jsonl and the continuation SQLite archives in llm-population/runs. It checks every recorded prior opinion and speaker side, plus exact schedule agreement across models for the first 195 rounds. No archive of private sessions is required for the portable checks.
