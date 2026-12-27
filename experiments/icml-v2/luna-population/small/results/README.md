# No vote switches in 175 rounds of Luna discussion

**None of the eight agents changed sides on any of the five issues.** The mean majority was 55% at every round. Four votes favored each side on gardens, notebooks, museums and meetings. On trains the split was two in favor and six against. No response landed at 50.

This exploratory run used the [eight-agent protocol](../PLAN.md) and its [extension](../HORIZON.md). The 175 rounds include the original 105. Each of 56 ordered pairs met 25 times. All 1,400 GPT-6 Luna replies passed the local receipt and replay checks, with zero recorded failed attempts. Collection took 21 minutes and 33 seconds. The paused five-society experiment and manual pilot contributed no responses.

![Observed and forecast mean majority and cumulative vote switches through round 175](luna.png)

[Vector figure](luna.pdf) · [Observed replies](responses.csv) · [All rounds](trajectory.csv) · [Scores](scores.csv)

## What the two forecasts got right

Both forecasts use the original opinions, topic schedule, speakers and directed records. Each model generates future statements from its own evolving state. There was no fitting to the new data. In the comparison below, error is the mean absolute difference from the observed mean majority at seven-round cycle endpoints, in percentage points. A switch is a change from one strict side to the other on a single issue.

| Trajectory | Round 35 | Round 70 | Round 105 | Round 175 | Error over 25 cycles | Switches |
|---|---:|---:|---:|---:|---:|---:|
| Observed Luna | 55% | 55% | 55% | 55% | — | 0 |
| Zero shift | 57.5% | 55% | 55% | 57.5% | 1.3 | 33 |
| Shared shift 0.792 | 57.5% | 70% | 100% | 100% | 27.4 | 24 |
| Hold every initial vote fixed | 55% | 55% | 55% | 55% | 0 | 0 |

The shared shift predicted unanimity from round 103 onward. No observed round reached consensus. At eight agents, the 90% cutoff requires all eight votes on every issue. Over the original 15 cycles alone, the errors were 1.33 points at zero shift and 15.67 at the reference shift.

The zero-shift forecast tracked the aggregate closely while changing 33 individual votes over time. Nine of its 40 final votes differed from their starts. A simple baseline holding votes fixed reproduced the entire observed vote sequence. We added this baseline and the switch counts after inspecting the outcome. They clarify why the aggregate comparison alone cannot establish that the true shift is zero.

## What moved

- Listeners kept the exact same opinion rating in 1,353 of 1,400 messages (96.6%). Of 47 changes, 44 were toward the speaker and three were away. The largest change was five points. Twenty-six of the 40 agent–issue ratings finished at a different number from their initial value.
- Across the 788 messages opposing the listener's current vote, 749 ratings stayed put, 38 moved toward the speaker and one moved away. The mean movement toward the speaker was only 0.17 points per opposing message.
- Average within-issue rating SD fell from 25.85 to 23.26. The number of agent pairs with a negative dot product of their centered opinions rose from 17 to 20 of 28. All eight vote patterns were distinct both initially and finally. These observations show stable disagreement with some changes in confidence. They do not show the emergence of two coherent opposing camps.

[Change counts](changes.csv) · [Trust diagnostics](diagnostics.json)

## What the intervention measured

For the 33 links with a 25/100 record and 23 with a 35/100 record, the calibration implied mean raw distrust +0.0158. That is an input to the model forecasts. It is **not a measurement of latent trust in this run**.

On all 56 first encounters, the post-message trust report equaled the supplied correct count. On returns, the reported rating changed in just 18 of 1,344 exchanges. Reports ranged from 20 to 35 throughout, and the final mean across directed links was 27.64. The first-contact cue and the prompt reminding listeners of their last rating could anchor these reports. There was no uncued comparison society. A lack of vote switches could reflect low responsiveness, and ratings alone cannot distinguish this from other explanations.

The schedule was selected for a large predicted difference, and the experiment follows one society. The 1,400 observations share histories. This is a case comparison with the specified model, with no estimate of consensus frequency across societies.

## Replay

Run from this directory with Python 3.10+, NumPy, SciPy and Matplotlib. The portable CSV has one row per call, one-based rounds, zero-based listener IDs, and the two integer replies. [The schedule](../schedule.py) and previous responses recover the topic, speaker, prompt and prior state. No new model requests are made.

```sh
python3 -B analyze.py --check
python3 -B plot.py
```

Omit `--check` to regenerate the numerical tables. The original working copy also supports `python3 -B export.py --check`. It verifies the local CLI archives, checks that the 840 replies in the original checkpoint are identical in the extension, and compares the extracted fields with the portable CSV. Private session metadata and raw CLI logs remain local.
