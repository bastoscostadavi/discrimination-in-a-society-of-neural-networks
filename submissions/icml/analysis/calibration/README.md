# Haiku probe data and joint calibration

The main fit uses only the 36 probes without group labels. See `../agreeableness` for that fit. The commands here reproduce the appendix sensitivity analysis.

These files reproduce the single-message fits, alternative trust readout, held-out opinion errors, and reduced-model rollouts from numeric observations. Run from this folder with Python 3, NumPy and SciPy. The saved results used NumPy 2.5.2 and SciPy 1.18.0. No network, API key or parent project is required.

```sh
python3 calibrate.py
python3 trust_check.py
python3 sensitivity.py
python3 verify.py
```

The scripts overwrite their result tables and leave the three input files unchanged. Small numerical differences are possible across optimizers and platforms, particularly for trust parameters at their bounds.

## Inputs

- `probes.csv` contains 252 isolated Haiku updates. The receiver's agreement with the speaker's side is `u` before and `y` after the message, in points out of 100. The two history columns give the receiver's current agreement with each earlier statement by that speaker, in presentation order. Blank entries indicate no such statement. The trust columns give the supplied prior rating, if any, and the new reported rating.
- `societies.csv.gz` contains the complete ordered numerical schedule and opinion observations for 1,350 exchanges across five 10-agent societies and 39,000 exchanges across five 40-agent societies. A batch of N consecutive rows for a population is a simultaneous round. The side is +1 or −1, and `before` and `after` measure agreement with the positive issue statement. Receiver and speaker indices refer to simulated agents within a run.
- `initial.json` gives their initial opinions and group signs. The five small populations use no labels, labels only, half the agents instructed to favor the in-group, all favoring the in-group, and all favoring the out-group. Large populations all use the no-label prompt. In a half-instructed population, the receiver's instruction determines the prompt on each exchange.

Issue indices 0 through 4 refer to gardens, trains, notebooks, museums and meetings. The relation is +1 within groups, −1 across groups and 0 for hidden labels. Prompt codes `nolabels`, `labels`, `in` and `out` distinguish the four receiver conditions.

## Estimation and prediction

For the seven prompt × relation combinations, the probe design supplies two replicates at each of six prior opinions for first encounters, and two replicates at each of four opinions × three prior trust ratings for encounters with a constructed history. This yields 84 first encounters and 168 probes with one or two previous statements.

`calibrate.py` minimizes squared opinion error in points on these probes, with 30 starts per nonlinear fit. The probit transform clips probabilities to [0.005, 0.995]. Each free field is in [−4, 4], the two gains are in [0, 8], and the stranger distrust field is in [−3, 3]. The opinion fit ignores reported trust. It builds latent distrust from any supplied history, sharing the gains and stranger prior across prompts. A negative distrust field gives positive influence.

`fits.json` contains the estimates. `scores.csv` compares one-step RMSE using the actual prior views, speaker side and interaction history. Each predictor is scored against the same next opinion. Population records never enter the numerical fit. The societies were archived before this comparison was designed, so these are retrospective tests.

- `persistence` copies the prior opinion.
- `no_shift` fixes both fields to zero. `a_only` fits four prompt-specific uniform fields. `a_b` adds three group fields, with the no-label group field fixed to zero. All three models refit the shared gains and stranger prior.
- `constant_fraction` fits one rate for movement toward the speaker, predicting u + λ(100 − u). `group_fraction` fits a separate rate for each prompt × relation combination. The rate minimizes squared opinion error subject to 0 ≤ λ ≤ 1. The seven fitted rates are ordered as hidden labels, then same and other for each of the labels-only, in-group and out-group prompts.

`rollouts.csv` uses only initial opinions, group relations, receiver instructions and the exchange schedule to simulate each predictor. The speaker side comes from the predicted opinion, with 50 emitting a positive message. Observed rows replay the recorded replies. Small societies are reported every round and large societies every cycle. The majority share uses strict sides of 50. Influence is the receiver's signed move toward the speaker divided by the available distance, clipped to [−1, 1], excluding zero distance. We average over meetings per directed pair, symmetrize when both directions are available, then average across unordered pairs. Alignment weights the symmetrized influence by the product of group signs, even for hidden groups. These are the scalar observation-model rollouts. The phase map uses a different simulation with vector opinions and time-dependent covariances.

## Sensitivity checks

`trust_check.py` counts direction of movement by experimentally supplied prior rating in `prior_trust.csv`. At prior ratings below 50, 97 of 112 receivers move toward the speaker. Using the literal distrust field −Φ⁻¹(t/100) would predict motion away for positive opinion gain.

`literal_opinion.json` checks the literal rating with the same opinion target and seven free fields as the main fit. The supplied rating replaces latent distrust on repeat encounters, leaving no history-dependent trust gain to estimate. First contacts use a fitted stranger prior. The four uniform shifts range from −1.17 to −0.84. Probe RMSE rises from 8.41 to 15.09 points.

`literal_fit.json` reproduces an alternative joint least-squares fit to reported opinions and trust. It uses the literal prior rating on repeated meetings, one common uniform field, three group fields, separate first and repeat trust gains, one opinion gain, and a stranger prior. Its estimate of a is −2.35. This comparison changes the targets and parameter sharing as well as the readout. Its joint error and the behavioral opinion error measure different outcomes.

`sensitivity.py` removes probes with a given focal issue, refits all predictors and scores only that issue's exchanges in the archived societies. Other views and prior statements remain in the prompt. This checks sensitivity to which issue is currently discussed. `issue_fits.csv` stores the full model fits and `issue_scores.csv` stores the per-issue and pooled one-step errors. All 20 uniform field estimates are positive. The fitted trust gain reaches both extremes of its allowed interval across folds.
