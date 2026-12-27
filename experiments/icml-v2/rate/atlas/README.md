# Collective order and individual response

These are the sources for Figures 1–3 in the [ICML v2 manuscript](../../../../submissions/icml-v2/). All computations use the archived discussions and local Bayesian simulations. There are no model API calls.

![Mean opinion overlap on the initial distrust and agreeableness plane, with opinion and trust directions for the two phases](phase_vectors.png)

![Conditional responses, strict vote switches and autonomous forecasts in held-out Haiku and Luna populations](forecast_order.png)

## Reproduction

Use Python 3.11 or later, NumPy, SciPy, Matplotlib and a C++17 compiler. Run in this folder, with the parent rate fits and anonymized rating archives present.

```sh
python3 -B simulate_map.py --workers 3
python3 -B measure.py
python3 -B switching.py
python3 -B plot.py
python3 -B check.py
```

To refresh the previews using Poppler, run the following commands in this folder.

```sh
pdftoppm -singlefile -scale-to 1800 -png phase_vectors.pdf phase_vectors
pdftoppm -singlefile -scale-to 1800 -png forecast_order.pdf forecast_order
```

Copy the three generated PDFs into the manuscript's figures folder after regenerating. The first command alone runs 7,812 trajectories of 780,000 exchanges. The second command includes independent rollouts on the two held-out schedules. If the CSV and NPZ files are present, the final two commands suffice to render and check the figures.

## Which data answer which question?

- **Figure 1** uses map.csv for the 21 by 31 reference sweep. Each row averages a common set of 12 seeds (2026121800 through 2026121811) at one time. All simulations use 40 agents, 5 random issues in 30 dimensions, asynchronous exchanges, common shift a, initial distrust U[-1,1] minus m and unit gain. The shared [kernel](../../channels/) works in the agenda subspace. We restore the initial perpendicular components for full opinion cosines and portraits. The horizontal coordinate is mean initial distrust (−m), the vertical coordinate is a. Color encodes mean_cosine, the mean cosine of full opinion vectors over distinct pairs. Bilinear interpolation is only for rendering. T_mu_sd is the sample standard deviation across seeds. vote_alignment stores the mean absolute vote margin, distinct from M, the mean squared margin.
- **Spokes** come from portraits.npz at the first seed, time 500. Each normalized opinion or directed trust row is projected onto the first two uncentered right singular vectors of its own matrix. Each projected direction is renormalized to unit length with the leading singular axis horizontal. No jitter is added. The trust diagonal is zero. examples.csv contains all seeds for the origin, both illustrations and exact microscopic fit coordinates evaluated at the reference gain. The markers are projections onto the plane, so they do not encode the two fitted gains.
- **Figure 2** keeps the first issue's sorting order in both vote matrices. Seed 42 independently permutes agents within each issue. B is the mean squared off-diagonal vote covariance and B_null the exact expectation under independent issue permutations. Ratings of 50 contribute zero. We compute order parameters before averaging societies. The right panel uses the same opinion overlap scale and LLM marker colors as Figure 1 to compare the map with the observed endpoints of all five populations per LLM.
- **Figure 3** compares the observed populations on held-out schedules 3 and 4 with the joint microscopic fit from fit.csv. The first column uses updates.csv to group conditional replies into ten-point bins of prior support during the first 39 rounds. The middle column shows how often listeners starting at 40–49 cross strictly above 50. The right column uses dynamics.csv to show vote alignment by round. Means and ranges are over two schedules, after averaging the autonomous predictions over 256 initial trust draws per schedule. None of these population measures enters estimation.

## Reproducing the switch comparison

The script switching.py uses only the jointly fitted parameters. It replays actual messages during first encounters with the original 48 initial trust draws. It verifies that their mean recovers the original one-step prediction. The expected count averages indicator values after applying the strict threshold to each draw separately. All starting bins below 50 are recorded by schedule in switching.csv, including the number of observed ratings ending at 50. The highlighted bin was selected after looking at the conditional response curves. Pooled rates divide total switches by total encounters. No new LLM responses are needed.

The [100-seed check](../phase/replicate.csv) uses separate paired seeds for four settings. The 12-seed map reuses seeds from the earlier sweep, so it is a descriptive extension.
