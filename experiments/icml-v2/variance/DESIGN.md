# Initial dispersion and the consensus crossover

The main comparison varies the common shift a in both update equations and the cross-link SD σ of raw initial distrust μ. Each directed link draws independently from the uniform distribution on [−√3 σ, √3 σ]. The mean is zero in expectation. At σ = 0 all links start at zero. The agent's uncertainty V starts at one in every condition. We preserve the remaining [vector experiment](../channels/README.md), including the 40 agents, five random unit issues in 30 dimensions, Gaussian opinion weights, identity covariance and random asynchronous schedule.

[sweep.py](sweep.py) fixes the 27 shift values and 13 dispersions, including 1/√3 from the paper, 0.058627 from the Luna calibration, and 0.378 from the sensitivity fit. The shift 0.791964 comes from the archived shared Haiku fit. The value 2.236782 comes from the exploratory Luna **opinion** fit. Applying this last number to both channels is a stress test. We have no measurement of the Luna trust shift.

Two additional rows use the fitted [Luna record mixture](../initial-trust/luna/README.md). We assign μ = 0.065252 with probability 0.614831 and −0.055223 otherwise. One row subtracts its population expectation and one preserves it. The latter tests the small residual bias separately from the distribution's shape. These inputs use the rounded published estimates. The two-point rows need not have the independent sign symmetry of the uniform rows.

## Outcomes

Each of 100 seeds fixes all draws across conditions. The first 40 overlap with the earlier channel experiment. Save positive vote counts at 5, 10, 50 and 500 exchanges per directed pair on average. Keep the final votes and counts of directed trust signs. Each message uses the speaker's current vote. The primary endpoint is the fraction of societies with at least 36 of 40 votes on the same side of **each** issue at time 500. A different side can win on each issue. This is an endpoint probability and can differ from the probability of ever reaching consensus.

Use the manuscript's first upward crossing of 50% with linear interpolation between shift grid points. Compute pointwise percentile intervals by resampling whole seeds jointly across all settings. Report a paired difference between the Luna-scale uniform row and the original uniform row. Consider earlier checkpoints and the stricter unanimity criterion as sensitivity checks. Inspect failures of consensus for exact two-camp structure, requiring two opposite agenda-wide vote patterns and matching signs of trust within and across those camps. Time, population size and issue count are finite. The grid estimates a crossover for this experiment.

The grid is fixed in the simulator. This note accompanies the run and makes no claim of independent preregistration.
