# Estimating agreeableness from isolated exchanges

From the manuscript directory, use Python 3 with NumPy, SciPy and Matplotlib.

    python3 -B analysis/agreeableness/run.py
    python3 -B analysis/agreeableness/run.py --check

The first command regenerates the five numerical files in this directory and the single-column figure `figures/individual_updates.pdf`. The second command refits all models and verifies the numerical results without writing files. All input data come from the adjacent `calibration` directory. Neither command makes API calls or modifies the broader calibration.

## Estimation

Only the 36 rows of `probes.csv` marked `nolabels` enter the fit. These contain 12 first encounters and 24 responses with a supplied history. We use `calibrate.py` with its design matrix restricted to the single indicator for this prompt, which equals one on every fitted row. The least-squares routine jointly estimates the uniform shift, opinion gain, trust gain and initial distrust with 30 starts. The uniform shift ranges from −4 to 4, the gains from 0 to 8, and initial distrust from −3 to 3. The zero-shift fit reestimates all three remaining parameters. Both fits update latent distrust from the supplied messages and ignore reported trust ratings. The numerical inputs, probit clipping and initialization are documented in `../calibration/README.md`.

The proportional baseline predicts a new support rating of u + λ(100 − u), with 0 ≤ λ ≤ 1 fitted by least squares to the same observations. Persistence uses the previous support rating. The fit parameters and training errors are in `fits.json`. Only the estimated uniform shift transfers to the vector model.

## Evaluation

The test sample contains the five 40-agent Haiku populations in `initial.json` and `societies.csv.gz`. Each one-step prediction uses observed prior views, the actual speaker position and each pair's earlier exchanges. Later observations never enter a prediction. Population outcomes never enter the parameter fit. The test is retrospective, and interactions share participants and histories.

- `scores.csv` gives root mean squared errors in rating points, pooled over exchanges, separately for each population and for two prior-support ranges. Opposed means prior support below 50 for the speaker's side. An undecided listener falls in the other range.
- `bins.csv` reports the figure values. Ten-point intervals include the lower endpoint and exclude the upper endpoint, except the final interval includes 100. We pool exchanges for the mean prior support, the observed change and each predicted change. The vertical bars span the five population means for the observed change in each interval.
- `issue_fits.json` and `issue_scores.csv` repeat estimation after omitting each focal issue from the isolated targets. We score only exchanges on the corresponding omitted issue and pool their squared errors across all five folds before taking the square root. An omitted issue may still appear in the listener's other ratings or earlier exchanges. These folds measure sensitivity to the choice of issues.
