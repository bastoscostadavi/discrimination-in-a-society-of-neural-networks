# Does the identity of a speaker's earlier argument help predict the next update?

This is the retrospective history control in the [cross-topic plan](../cross-topic/PLAN.md). We use only the first two cycles of the five 40-agent Haiku populations. Of 7,800 directed pairs, 6,269 discussed different issues on their first and second encounters. The scalar rule and its coefficients come from the [36 isolated probes](../responses/README.md). All comparisons use the same fitted coefficients without recalibration.

**The frozen stranger prior predicts second-encounter updates more accurately than the learned distrust field in each of the five populations.** The small difference between using actual and shuffled histories almost disappears with exact matching on current support.

| Second encounters | Count | Actual history | Frozen prior | Shuffled history |
|---|---:|---:|---:|---:|
| All, ten-point bins | 6,269 | 4.509 | 3.782 | 4.560 |
| All, exact support | 6,269 | 4.509 | 3.782 | 4.510 |
| Binned cells with ≥5 cases and varying first support | 6,210 | 4.408 | 3.739 | 4.458 |
| Opposed, ten-point bins | 63 | 10.211 | 8.092 | 10.079 |
| Opposed, exact support | 63 | 10.211 | 8.092 | 10.245 |
| Opposed, binned cells with ≥5 cases and varying first support | 41 | 8.386 | 6.588 | 8.370 |

The scores are root mean squared errors in rating points. A prior of 50 is undecided. For each encounter, support is the listener's **pre-message** rating oriented toward the speaker's side. On the second encounter, each rule uses the actual current rating and message. The first encounter enters only through the latent distrust field, updated from the first support value. Freezing keeps the initial field. Shuffling reallocates the updated fields among matched observations, without changing any second messages, outcomes or listener views.

## Matching and overlap

We match on population seed, second issue, message side and second support in bins [0,10), …, [90,100]. The sensitivity analyses replace bins with exact second support, or add the first issue or listener identity. These matching choices were made retrospectively. Under a uniform random permutation in a cell of size m, each observation receives each history with probability 1/m. We average the squared errors over every possible donor exactly, pool across observations, then take the square root. This yields the root of expected MSE. No Monte Carlo draws or statistical significance tests enter the comparison.

In [scores.csv](results/scores.csv), the full sample keeps singleton histories unchanged. The overlap subset requires at least five observations with at least two distinct first support values per cell. The no-self sensitivity excludes the original donor where a swap is possible. The columns `different_u1` and `both_signs` count observations in cells with varying first support and with first support on both sides of the fitted trust threshold, respectively.

Of the 63 opposed cases, 45 came from one population. Eleven had no other history in their ten-point cell. Only eight were in cells with donors on both sides of the fitted 21.42 threshold, all eight in the same population. Exact matching leaves just three such observations. Neither of the two Haiku cases with second support 35 began at 15, 35 or 65. No archived case supplies both the returning-speaker and stranger responses requested by the paired intervention.

## Who heard an opposing message?

[Support counts](results/support.csv) include an auxiliary description of the first two GPT-6 Luna cycles on the same schedules. The bins use the Haiku threshold for comparability. We did not fit Luna or apply Haiku response forecasts to Luna.

| First support | Haiku count | Haiku moving toward | Mean movement | Luna count | Luna moving toward | Mean movement |
|---|---:|---:|---:|---:|---:|---:|
| Below 21.42 | 3 | 3 | +19.00 | 322 | 87 | +1.47 |
| 21.42 to below 50 | 12 | 12 | +15.42 | 738 | 258 | +1.88 |
| At least 50 | 48 | 48 | +15.83 | 1,167 | 342 | +1.59 |

Movement is toward the second message, averaged over all observations in the cell including zero moves. No opposed listener moved away in these subsets. Model versions, wrappers and the evolving distribution of second views differ. Repeated observations share agents and conversations. The first-history assignments are endogenous, so the controls describe prediction and support coverage only. They cannot establish a causal effect of returning speakers.

## Reproduction

Run from this directory with Python 3.10+, NumPy and SciPy. The first two commands verify the shipped analysis. The third regenerates both tables without contacting a model.

```sh
python3 -B -m unittest -v
python3 -B history.py --check
python3 -B history.py
```

The Haiku archive and functions are in [responses](../responses/). The compressed [Luna ratings](data/luna_after.csv.gz) contain only the 40 updated views at each round in the order of Haiku's shared schedule, with seeds 0–4 and 78 rounds per seed. We regenerate pre-message views and speaker sides from the shared initial matrices. With the source archive available, run the following optional check against the five original `luna-n40-c5-nolabels-s*/records.jsonl` files. It verifies the shared schedules and reconstructed fields. Removing `--check` regenerates the compact ratings and both result tables.

```sh
python3 -B history.py --luna-runs ../../../llm-population/runs --check
```
