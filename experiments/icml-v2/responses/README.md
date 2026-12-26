# Does learning whom to trust improve predictions?

This retrospective analysis tests scalar response rules on five archived Haiku populations of 40 agents. We fit each rule on 36 isolated no-label exchanges. **Holding trust fixed lowered one-step error at return visits in all five populations.** The comparison tests the predictive value of a specific update rule. It cannot establish whether Haiku learned about individual speakers.

| Rule | First RMSE | Repeat RMSE | All RMSE | Mean majority at round 39 | Societies at consensus by the round 195 endpoint | Correct final majority sides |
|---|---:|---:|---:|---:|---:|---:|
| Observed | — | — | — | 97.1% | 5/5 | — |
| Keep the previous view | 12.26 | 3.65 | 6.38 | 57.1% | 0/5 | 16/25 |
| Move a constant fraction | 6.69 | 5.13 | 5.48 | 91.0% | 5/5 | 18/25 |
| Zero shift, learning trust | 6.80 | 4.58 | 5.10 | 89.7% | 5/5 | 18/25 |
| Shared shift, learning trust | 5.91 | 4.14 | 4.55 | 89.3% | 4/5 | 20/25 |
| Shared fit with trust frozen | 5.91 | 3.74 | 4.26 | 89.3% | 5/5 | 20/25 |
| Zero shift, fixed trust refit | 6.66 | 4.51 | 5.02 | 90.4% | 5/5 | 18/25 |
| Opinion shift, fixed trust refit | 6.22 | 3.67 | 4.30 | 86.7% | 5/5 | 17/25 |

During the first cycle, every directed pair meets exactly once. Updating or freezing a pair's trust after that meeting gives identical first-cycle predictions if all other coefficients agree. Of 1,984 opposing messages, 1,877 came at first contact. The remaining 107 break down as 0, 11, 80, 6 and 10 by population. Keeping the previous view scores well on repeat visits because disagreement has largely disappeared.

For 6,269 second meetings about a different issue from the first, just 63 messages faced an opposing listener. All 63 listeners moved toward the message. Their one-step RMSE was 10.21 with the shared fit and 8.09 with trust frozen. These cases lack a matched new-speaker control. They do not identify the effect of a returning speaker. The 39,000 observations share agents and histories. Only five independent population starts are available.

## How the comparison works

- **Fit.** The input is support for the speaker's side, expressed on a 0–100 scale. We convert probabilities clipped to [0.005, 0.995] into normal quantiles. Each earlier statement updates the latent distrust of that speaker. We fit the new rating by bounded least squares using 30 starts and a fixed random seed. Shifts are in [−4, 4], gains in [0, 8] and initial distrust in [−3, 3]. No trust ratings or population outcomes enter the fit.
- **Variants.** The shared fit uses one shift in both the opinion and trust updates. The frozen version sets only the trust gain to zero after estimation. In both fixed-trust refits the gain is zero throughout estimation. The opinion-only and trust-only fits allow learning in both channels, shifting one channel at a time. The separate fit estimates both shifts freely. The shared and separate fits reach the upper trust-gain bound. The small probe set provides limited information about the individual parameters.
- **One-step prediction.** Each model receives actual pre-message views and the speaker's actual side. It maintains its own trust from previous exchanges. RMSE is in rating points. A listener is opposed when prior support for the stated side is strictly below 50. A speaker at 50 sends the positive message.
- **Autonomous forecast.** Only starting views and the sequence of receivers, speakers and issues are supplied. Each rule generates future messages from its own views and updates all receivers simultaneously. These are scalar forecasts with constant gains. The full vector model with evolving covariances is a separate experiment.
- **Outcomes.** At each round the larger strict side on each issue is divided by 40, counting undecided agents in the denominator. Consensus requires at least 36 agents on one side of **each** issue. Mean majority averages over the five issues. The trajectory error averages the absolute difference in this mean for each matched population and round, in percentage points. At the last round we compare the predicted and observed majority side on each of 25 population–issue pairs. A predicted tie misses a strict majority. The archive favors the proposal on 23 of 25 pairs, so an always-positive rule would score 23/25.

## Files and reproduction

Run from this directory with Python 3.10 or newer, NumPy and SciPy. The supplied results used Python 3.13, NumPy 2.5.2 and SciPy 1.18.0. The scripts run offline.

```sh
python3 -B -m unittest -v
python3 -B run.py --check
python3 -B run.py
```

The first two commands check the analysis without overwriting data. The third regenerates the six result tables.

- [fits.csv](results/fits.csv) gives fitted coefficients and training errors. [scores.csv](results/scores.csv) contains pooled and per-population one-step errors, sample sizes and movement counts. Empty scores indicate an empty sample.
- [ablations.csv](results/ablations.csv) pairs each adaptive fit with its own frozen counterpart, keeping its original opinion rule and starting distrust. On all repeat encounters the paired RMSEs (adaptive, frozen) are 4.141 and 3.738 for the shared shift, 4.578 and 4.576 for zero, 3.641 and 3.627 for the opinion shift alone, 4.664 and 4.543 for the trust shift alone, and 4.207 and 3.565 for separate shifts. For the 107 opposed repeats, the zero and opinion-only fits do slightly better with an evolving field. This exploratory comparison reuses the same observations and supplies no independent validation.
- [rollouts.csv](results/rollouts.csv) summarizes autonomous forecasts. [trajectories.csv](results/trajectories.csv) gives the pooled mean and range across the five populations by round. [endpoints.csv](results/endpoints.csv) gives individual crossing times and winners (+1 for, −1 against, 0 tied). A sustained crossing persists to round 195. Empty crossing times indicate no such crossing.
- [data](data/) contains the anonymous no-label subset from the December 26 ICML archive. The original inputs under `submissions/icml/analysis` are `calibration/{probes.csv,initial.json,societies.csv.gz}` and `agreeableness/fits.json`. [extract.py](extract.py) selects the 36 no-label probes, the five starting matrices and the 39,000 numeric records from populations large0 through large4. It omits class, prompt and trust reports. The original coefficients are retained in [reference.json](data/reference.json) and used for replay after independently refitting and checking agreement.

If the original archive is available, these commands check the extraction and analysis against it. Replace the path with another compatible archive as needed.

```sh
python3 -B extract.py ../../../submissions/icml/analysis --check
python3 -B run.py --analysis ../../../submissions/icml/analysis --check
```
