# Does the model predict consensus on the actual Haiku schedules?

The same initial trust can make both models reach consensus. What distinguishes them is often **how quickly agreement develops**. This retrospective simulation uses 46,800 archived Haiku exchanges. It makes no model calls.

![Observed and simulated majority trajectories on the two schedules](matched.png)

## Results

The table reports mean majority share, the number of populations reaching 90% on every issue at the endpoint, mean absolute error (MAE) in the trajectory of mean majority share, and how many issue winners the simulation predicted correctly. Errors are in percentage points (pp). The same fitted prior is used for both shifts, without refitting. All rows use shared trust. Counts of correct winners concern the deterministic forecasts.

| Issues | Prior | Shift | Round 39 | Endpoint | Consensus | MAE (pp) | Winners |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Observed | — | 100% | 100% | 5/5 | — | — |
| 1 | Symmetric | 0.792 | 54.84% | 54.84% | 0/5,000 | 38.08 | — |
| 1 | Fitted | 0.792 | 98.0% | 98.0% | 5/5 | 11.87 | 3/5 |
| 1 | Fitted | 0 | 100% | 100% | 5/5 | 3.82 | 3/5 |
| 5 | Observed | — | 97.1% | 99.7% | 5/5 | — | — |
| 5 | Symmetric | 0.792 | 56.72% | 75.08% | 0/1,000 | 34.80 | — |
| 5 | Fitted | 0.792 | 68.4% | 99.2% | 4/5 | 10.63 | 17/25 |
| 5 | Fitted | 0 | 80.8% | 100% | 5/5 | 5.40 | 18/25 |

Each cycle consists of 39 synchronous rounds. Every agent hears every other agent once before anyone returns. The one-issue pilot ends after one cycle and the five-issue study ends after five. In the pilot all five populations reached unanimity by round 13. All 730 listeners who strictly opposed the other agent's own vote moved toward it, 277 of them crossing to the speaker's side. A speaker at exactly 50 expresses the positive argument but is undecided when counting votes. We exclude such speakers from the 730. In the five-issue study four populations met the consensus criterion by the end of cycle one. A listener's updated assessment of an individual speaker cannot influence any later decision within that first cycle.

### When the forecasts diverge

At a common initial reliability of 60%, the models yield different outcomes on the five-issue schedules. With the shift applied to both channels, sharing trust across topics gives 98.4% mean majority and 4/5 populations at consensus after five cycles. Separate histories give 85.8% and 0/5. Freezing initial trust gives 83.9% and 0/5. With shared trust, applying the shift only to trust gives 4/5, applying it only to opinions gives 0/5 and setting it to zero gives 0/5.

We selected this example after inspecting the full 50–95% grid. It is a candidate for testing on new populations. Initial reliability is a mathematical prior. Whether a prompt can induce this prior requires an independent measurement.

## Design

The five original populations of 40 agents supplied their initial ratings and 195 rounds of partner and topic assignments. Each one-issue pilot shared a starting column and the first 39 rounds of pairings with the corresponding original population. Seeds 0–4 respectively discussed gardens, trains, notebooks, museums and meetings. The pilot used a different runtime wrapper and one seed per topic. It permits a comparison against model forecasts on the same schedules. These two cohorts alone cannot identify a causal effect of agenda size.

We implement the vector model in the orthogonal issue basis. Each initial opinion coordinate is √2 times the inverse normal CDF of its support rating divided by 100. The initial covariance is the identity, and each directed trust variance starts at one. Orthogonality keeps the opinion covariance diagonal and confines direct opinion changes to the discussed topic. Every round uses the pre-round opinions of all speakers and receivers. Simulations generate all subsequent votes autonomously. Only scoring uses observed responses.

- **Symmetric.** Each directed distrust mean is drawn independently from the uniform distribution on [−1,1]. The one-issue experiment uses 1,000 draws per layout, the five-issue experiment 200. Draws use NumPy's default generator seeded by [20261221, layout] in first-contact order. They are matched across model variants within a protocol. Simulation draws quantify prior sensitivity within five starting layouts.
- **Fitted.** The 36-probe scalar fit gives the initial normalized distrust field −1.24663, corresponding to 89.37% reliability. We assign this field to every ordered pair as a sensitivity analysis. For the grid we set the field to the negative inverse normal CDF of the chosen reliability. We use the vector model's evolving covariances throughout.
- **Shift.** Zero or 0.79196434 applies to both updates. In five-issue diagnostics, `opinion` shifts only the opinion mean and covariance, and `trust` shifts only the distrust mean and variance. Under frozen trust the latter has no effect.
- **Memory.** A pair shares one directed assessment, keeps a copy for each topic initialized at the same value, or keeps its original assessment fixed. In the pilot each pair meets just once, so all three give identical votes.

## Reproduction

Python 3 with NumPy and SciPy suffices for replay. Matplotlib renders the figure. Run the following from this directory.

```sh
python3 -B checks.py
python3 -B compare.py --check
```

To regenerate the tables and figure, run `python3 -B compare.py` followed by `python3 -B plot.py`. The portable numeric archive `observations.npz` contains the initial ratings, speaker, issue and updated rating for each receiver and round, the one-issue responses, and two scalar fit parameters. No prompts or runtime credentials are required.

With the original repository archives available, `python3 -B archive.py` independently reconstructs the snapshot from `submissions/icml/analysis` and the receipt audit in `llm-population/single-issue`. The optional `--build` flag rewrites it. Run `python3 -B checks.py --original` to compare all 800 rows of the original Bayesian pilot calculation and all state variables of representative five-issue forecasts against the dense vector simulator.

| File | Contents |
|---|---|
| `observed.csv` | Strictly opposing exchanges, listener responses and first threshold crossings |
| `by_layout.csv` | Per-layout results after the first and last cycles |
| `comparison.csv` | Equal-weight means across the five layouts, with total simulation counts |
| `curves.csv` | Round-by-round mean majority shares for the primary conditions |

The table fields use fractions. `majority` averages the larger side's share over issues. `consensus` checks the 90% criterion on every issue. `majority_mae` averages absolute differences in majority share after averaging over issues within each layout, draw and round. `pro_mae` averages absolute differences in support for the positive side separately on each issue. Both errors include rounds 1 through the stated cycle endpoint. `side_match` counts the fraction of all issues with the same strict winner at the checkpoint, treating ties as misses. The simulations measure agreement, with no ground truth for these questions.
