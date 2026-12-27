# One exploratory Luna society

The 40-agent batch stopped at a complete boundary before the small run. Use a new, separate society of eight agents. The 600 observations from the larger study and any diagnostic subagent transcripts do not enter this experiment.

## Size choice

We compared sizes 6, 8, 10 and 12 on the original seed-zero schedule generator under both model shifts. At 15 cycles the eight-agent layout produced a large forecast difference with a small number of calls. The choice used the theoretical forecasts, so this is an exploratory example selected for separation. It cannot measure consensus frequency or establish a general phase boundary.

## Design

The eight agents discuss the five original proposals. The initial rating of each statement is sampled from 15, 25, 35, 65, 75 and 85. The same circle tournament, seed and issue sampler as the original no-label protocol generate 15 shuffled cycles of seven rounds each. In each round four pairs exchange positions in both directions. The issue can differ by direction. Statements use pre-round votes, with an exact 50 sending the positive statement. Every response updates only its indicated issue and the rating for that speaker. Subsequent encounters retain all earlier statements and the latest trust rating from that listener about that speaker.

Draw 0 of the fitted record mixture gives 33 directed edges with a 25/100 prior and 23 with a 35/100 prior. Their mean fitted distrust is +0.01577. This value is inferred under the scalar model. No explicit trust rating is assigned by the experimenter. First-contact prompt wording differs from calibration only in the population size and the listener's actual views. The session wrapper follows the existing Luna CLI population protocol.

One study costs 8 × 7 × 15 = 840 accepted responses. Run to the fixed endpoint regardless of observed agreement. Field a is never included in the prompts. The [two theoretical trajectories](forecast.csv) run on the exact same agenda, ratings, cues and schedule. The 195-round 40-agent forecasts do not apply here.

| Round | Meetings per directed link | Mean majority at zero shift | Mean majority at shift 0.792 |
|---|---:|---:|---:|
| 0 | 0 | 55.0% | 55.0% |
| 35 | 5 | 57.5% | 57.5% |
| 70 | 10 | 55.0% | 70.0% |
| 105 | 15 | 55.0% | 100.0% |

## Measurements

Report the mean of the larger strict vote fraction on each of the five issues at rounds 35, 70 and 105. Ties contribute to neither side. At N = 8 the usual 90% threshold requires 8 of 8 on every issue. Check whether this persists through the final seven rounds. Compare mean absolute errors in the mean majority at the 15 cycle endpoints. Report issue votes and opposing pairs. Lack of unanimity alone is insufficient evidence for two opposing camps. No parameter is fit to this trajectory.
