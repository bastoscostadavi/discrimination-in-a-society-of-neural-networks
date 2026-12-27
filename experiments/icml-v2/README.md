# What drives consensus in LLM populations?

These experiments accompany the [ICML v2 manuscript](../../submissions/icml-v2/main.pdf). Each directory contains its own methods, inputs, scripts and outputs. The Haiku population analyses reuse archived model responses. The new vector trajectories are simulations. The paired speaker experiment and Haiku trust calibration remain open. The Luna first-contact study, dispersion sweep and eight-agent test followed the manuscript.

| Question | Analysis and outputs | Main observation |
|---|---|---|
| Where do unprompted LLM populations lie in the phase diagram? | [Rate, initial trust and perceived agreement](rate/) | Initial trust explains most of the improvement. Both rating fits give positive agreement shifts. Direct trajectory fits leave Haiku’s shift uncertain and favor a negative shift for Luna. |
| Which shift changes the outcome? | [Separate opinion and trust shifts](channels/) | In the reduction only the trust shift changes limiting votes. In 40 matched vector simulations at the fitted trust shift, changing the opinion shift reversed 32 of 200 winners even though both conditions ended in unanimity. |
| Does updating trust help predict the next rating? | [Scalar fits, ablations and autonomous forecasts](responses/) | Freezing the fitted trust reduced repeat-encounter RMSE from 4.14 to 3.74 points across 31,200 messages. Keeping the prior rating scored 3.65. |
| Does the identity of the first speaker matter to the forecast? | [Conditional history permutation](history/) | For 6,269 second encounters on a new issue, actual and permuted histories gave nearly identical errors. Only 63 messages met opposition. |
| Can the model predict when the population converges? | [Matched one- and five-issue simulations](populations/) | With the same high initial trust, removing both shifts reduced trajectory error from 10.63 to 5.40 percentage points over 195 rounds on five issues. |
| Would a returning speaker change the same listener's response? | [Paired cross-topic design and pilot](cross-topic/) | There are 193 verified first responses, no complete pairs and no measured effect. The model predictions are saved separately. |
| Can we induce a symmetric distribution of trust in strangers? | [Initial trust calibration](initial-trust/) | A six-level approximation gives mean majority 75.0% in the matched model versus 74.3% under continuous uniform distrust. Haiku validation is pending. |
| Can prompts bring mean initial trust close to zero? | [GPT-6 Luna first encounters](initial-trust/luna/) | In 440 replies, the six-level target failed. Two records gave mean fitted distrust +0.019 on new starting views, with SD 0.059 between levels. A positive opinion shift did not improve prediction. |
| How much does initial trust variation matter? | [Consensus phase diagram](variance/) | The shared shift at 50% consensus moves from 0.285 under the original uniform prior to 0.304 at the narrow Luna spread. The effect reverses at short horizons. |
| Would the calibrated record mixture lead to consensus in Luna? | [Eight-agent society](luna-population/small/results/) | Across 175 rounds and 1,400 replies, no agent switched sides. The zero-shift model tracked average agreement within 1.3 percentage points on average but predicted 33 switches. |

The five 40-agent populations with five issues supply the same 39,000 exchanges for the response, history and schedule analyses. Those results are dependent. The one-issue pilot adds 7,800 exchanges and changes the wrapper. The additional simulations quantify variation under the model, without adding independent LLM populations.

## Verify offline

From the repository root, use Python 3.10 or newer with NumPy, SciPy, Matplotlib and a C++ compiler.

```sh
python3 -B experiments/icml-v2/verify.py
```

The checks cover numerical integration, the compiled updates, both archived simulation grids, replay of one seed at each horizon, the response fits and scores, the permutation analysis, the population comparisons, the incomplete pilot, the initial trust protocol, both Luna panels and the dispersion sweep. Each module's README gives commands to regenerate its tables or run additional provenance checks against original archives. Full grid regeneration is separate from the seed replays. Haiku collection requires an explicit run command in [cross-topic](cross-topic/README.md) or [initial-trust](initial-trust/README.md). The offline checks never issue requests.

## Reading the comparisons

The scalar zero-shift benchmark fits its remaining parameters on the same 36 probes. In contrast, the vector comparison fixes the initial trust and changes the two shifts together. Freezing trust keeps its value constant after every message. These three comparisons answer different questions. All LLM forecasts are retrospective. We selected the longer simulations and the 60% prior example after viewing the respective grids.
