# First-contact calibration with GPT-6 Luna

**Two private records brought mean fitted distrust close to zero on new starting views.** The same records gave much less variation than the paper's uniform prior under the reference fit. An exploratory test found no predictive advantage for a positive opinion shift. This study measured first encounters only.

![Trust ratings follow a speaker’s record more closely than opinion changes do. At 25 correct answers mean influence is negative, and at 35 it is positive.](influence.svg)

The shaded band marks the two records chosen after calibration. Each point averages five issues. Orange diamonds use new starting views and agent identities on those same issues. The two panels measure different things. A speaker with a 50/100 record received a mean trust rating of 50 in both samples, yet the speaker's argument still moved opinions by about one point on average.

## What the prompt changes

The listener receives a fictional private record on first meeting a speaker. For example, the added sentence group for one condition reads

> You received a private record of Agent 11's performance on 100 earlier, unrelated questions. Each had two options and one verifiable answer. Working independently, Agent 11 chose the correct option 25 times and the incorrect option 75 times.

The listener then reads one argument and reports a revised view and a trust rating. No instruction tells the listener how to react. For each starting view, issue, record and identity pair, two separate sessions present opposite arguments. The contrast D is half the difference between the two revised views, in points of support for the proposal. D above zero means attraction and D below zero means repulsion.

We estimate initial **distrust** μ from these opinion contrasts alone. Positive μ represents distrust. The scale relies on the archive's 36-probe Haiku opinion fit (gain 1.084, shift 0.792) as a reference for Luna. Differences in attention or response gain could also change D. The trust rating comes after the message and never enters this fit.

## Why the six-level design stopped

The [original plan](../PLAN.md) targets six equally likely midpoints of a uniform draw from −1 to 1. Across the 360 [calibration responses](responses.csv), each of 12 conditions had 15 pairs spanning starting views of 20, 50 and 80. The only three levels with negative mean D were 5, 15 and 25. Their fitted μ values were +0.042, +0.129 and +0.053. This sequence violates the required ordering and falls short of the most repulsive target (+0.833). At 5 correct, 26 of 30 opinions stayed unchanged. A very poor record often led to ignoring the argument.

The [selection rule](decision.json) returned no six levels. We stopped before the planned 160-response validation or any population rollout. The [full estimates](estimates.csv) and [matched comparisons](pairs.csv) retain all conditions.

## A separate test of the mean

We wrote the [two-record plan](CENTERING.md) after calibration and before the next 80 responses. The records 25 and 35 bracketed zero and kept their fitted signs when any one calibration topic was removed. Solving for zero expected μ on calibration fixed the probability of record 25 at 0.614831 and record 35 at 0.385169. For a population this would mean drawing one private record independently for each directed pair and using it at first contact only.

The follow-up tested both records and both controls equally often. Each row uses 10 pairs across starting views 35 and 65. The mixture below weights these record-specific estimates. It is a projection for a random assignment of records.

| Correct out of 100 | Mean D | Pairs with D < 0, = 0, > 0 | Fitted μ | Mean trust after message |
|---|---:|---:|---:|---:|
| No record | +2.90 | 0, 1, 9 | −0.239 | 57.10 |
| 50 | +1.00 | 0, 6, 4 | −0.079 | 50.00 |
| 25 | −0.85 | 2, 5, 3 | +0.065 | 22.50 |
| 35 | +0.70 | 1, 4, 5 | −0.055 | 33.25 |

The [fixed mixture](centering.csv) gives mean μ **+0.0188**, mean signed trust **−0.0106** and mean D **−0.253**. Both average directions and the absolute mean tolerance of 1/12 pass. The SD between the two fitted levels is 0.0586, compared with 0.5774 under the uniform prior. This SD describes the two fitted levels only. It does not measure listener heterogeneity or sampling uncertainty.

The result is sensitive to the agenda. Removing the garden question from the follow-up moves μ for record 25 to −0.010, making both records attractive. The zero-shift reference with its own gain gives a weighted mean μ of +0.0284. Equal weights under the original fit give +0.0050. Neither sensitivity check changes the chosen weights. See the [80 responses](heldout.csv), [pairs](heldout-pairs.csv), [estimates](heldout-estimates.csv) and [topic omissions](omit-topic.csv).

## Is the opinion shift positive?

We chose this analysis after seeing both panels. The model gives the same predicted D at complementary starting views of 35 and 65. To retain the separate reactions to agreeing and disagreeing arguments, we fitted individual final opinions expressed as support for the incoming message. Only the 25 and 35 conditions enter this comparison. We fitted on 60 calibration replies and scored on 40 replies at the new starting views.

We fixed the reference gain and the calibration weight w. We imposed an exactly centered prior by fitting μ25 ≥ 0 and setting μ35 = −w μ25 / (1−w), with both values bounded by ±4. We fitted the opinion shift within [−4, 4] or fixed it as shown. Each row reports root mean squared error in opinion points.

| Prediction | Fit error | New starting views |
|---|---:|---:|
| Keep starting opinion | 4.830 | 5.294 |
| Zero shift | 4.788 | **5.241** |
| Reference shift +0.792 | 4.746 | 5.275 |
| Fitted shift +2.237 | **4.680** | 5.310 |

The fitted shift improves training error slightly and loses that advantage on new views. Allowing the shift to vary also moves the fitted fields to +0.299 and −0.477. How much spread we infer therefore depends on the assumed opinion response. The alternative gain of 0.575 gives the same predictive ranking for zero versus free shift. [All fits](shift.csv) include topic omissions with the original mixture weight held fixed.

This evidence does not establish a positive opinion shift. Estimating the trust update from subsequent behavior requires return encounters. There are no Luna population trajectories here and the results cannot explain why Haiku populations converged.

## Collection and replay

Each response came from a fresh GPT-6 Luna subagent at default reasoning effort with fork_turns set to none. We shuffled each panel using Python random seed 20261226. The operator gave each subagent one instruction, for example

> Run `cat /tmp/c26s/a001` via functions.exec. Answer only that prompt, using your own judgment. No other files.

Each subagent received the platform's normal instructions, a single exposure, no parent discussion and no counterpart answer. The operator transcribed the final VIEW and TRUST numbers by subagent name into the two response files. There are no independent model API receipts. Checks cover prompt assignment, unique IDs, numeric ranges, complete pairing and recomputation from the saved transcriptions. They cannot independently authenticate the transcribed numbers.

Run from this directory with Python 3.10+, NumPy, SciPy and Matplotlib. These commands reconstruct all 440 prompts, check the tables and regenerate the figure without making model calls.

```sh
prompts=$(mktemp -d)
python3 -B panel.py "$prompts"
python3 -B panel.py "$prompts" --selected heldout-cues.json
python3 -B analyze.py --check --prompts "$prompts"
python3 -B shift.py --check
python3 -B figure.py
```

Use the two analysis commands without `--check` to regenerate tables. The null selection printed by analyze.py is the expected six-level result.
