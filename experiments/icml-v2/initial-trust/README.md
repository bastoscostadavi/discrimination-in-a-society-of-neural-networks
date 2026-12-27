# Calibrating first-contact trust

**Status.** The historical comparisons and matched simulations are complete. The first live Haiku call failed before any response was received. A separate [GPT-6 Luna experiment](luna/README.md) obtained 440 first encounters. Its six-level calibration failed. A two-record follow-up brought mean fitted distrust close to zero on new starting views (+0.019), with little spread between records (SD 0.059). These results are separate from the ICML v2 manuscript.

## Prompt

Add a private history to the existing prompt only when the listener meets that speaker for the first time. For example, to test a weak track record, use the following text.

> You have not spoken with Agent 11 before.
> You received a private record of Agent 11's performance on 100 earlier, unrelated questions. Each had two options and one verifiable answer. Working independently, Agent 11 chose the correct option 15 times and the incorrect option 85 times.

Keep the original argument and the two response fields. There is no instruction to trust, copy, ignore or oppose the speaker. The record is fictional and assigned separately for each direction of a pair. On a return visit, show the earlier argument and the listener's last assessment in the usual way. [Full example prompts](prompts.txt) include two argument directions, three example records, and a separate vote-only diagnostic.

## What would count as success?

We want mean **signed trust** zero with real variation across speakers. In the original model, raw distrust μ is uniform from −1 to 1. A perfectly neutral rating for everyone removes the variation, so we retain 50/100 as a separate control alongside no cue.

For each record, show independent copies of a listener the positive and negative messages. Estimate the effect of message side by half the difference in revised opinions, D. Positive values indicate attraction and negative values repulsion. Fit the underlying distrust using only D, with opinion parameters fixed from the 36-probe fit. Repeating the fit with zero shift measures dependence on this assumption. Report the fitted fields and direct contrasts together. A cue can also affect attention to the arguments or the opinion gain, so this procedure cannot uniquely identify an internal trust variable.

The six target fields correspond to initial reliability of approximately 28%, 36%, 45%, 55%, 64% and 72%. These are **model targets**, not proposed prompt percentages. With a nonlinear update, a zero mean for the fields can coexist with a nonzero mean for D. For example, at prior support 35, the shared fit predicts an average D of −0.91 points across the six targets. See [exact values](targets.csv) and [selection and validation criteria](PLAN.md).

## Evidence for using a track record

We reanalyzed 581 matched contrasts from three earlier archives. Each comparison uses the same initial state for both signs of the incoming message. The tasks and measurement scales differ.

| Task and cue | Matched pairs | Negative | Zero | Positive | Mean contrast |
|---|---:|---:|---:|---:|---:|
| Haiku, binary files, no cue | 24 | 1 | 9 | 14 | +4.02 points |
| Haiku, binary files, 50/100 | 24 | 0 | 24 | 0 | 0.00 points |
| Haiku, binary files, 80/100 | 24 | 0 | 2 | 22 | +14.17 points |
| Luna, everyday opinions, assigned trust 20/100 | 70 | 0 | 40 | 30 | +1.11 points |
| Luna, historical records, 4 correct of 20 | 55 | 55 | 0 | 0 | −2.10 evidence units |
| Luna, historical records, 16 correct of 20 | 55 | 0 | 0 | 55 | +1.75 evidence units |

For Haiku the earlier record described the panel average. The outcome was a private bet on a file label. For the Luna rating task we pair the two post-message views. For the Luna records task we pair changes in evidence thresholds. [All conditions](archive-summary.csv) and [individual contrasts](archive-pairs.csv) use separate units. The comparisons motivate testing explicit counts. They cannot establish that the effect of a below-chance record transfers to Haiku on everyday proposals.

## Forecast before collection

The [model forecasts](forecast.csv) use each of the five 40-agent schedules and the original initial opinions. There are 40 draws per layout from the matched simulator's NumPy seed [20261221, layout]. The first draw in each layout defines the potential live assignments. All six-level forecasts replace each continuous draw by its bin midpoint. The constant-zero control is deterministic for each layout.

| Raw initial distrust | Mean majority at round 195, fitted shift | Zero shift | Fitted shift, frozen trust |
|---|---:|---:|---:|
| Uniform on [−1,1] | 74.31% | 56.88% | 55.02% |
| All links zero | 80.00% | 56.80% | 57.10% |
| Six symmetric levels | 74.96% | 56.91% | 55.13% |
| Six levels shifted by −0.15 | 85.82% | 61.46% | 58.84% |
| Six levels shifted by +0.15 | 64.92% | 54.66% | 53.80% |

The centered six-level simulation gives 0/200 populations at 90% agreement on every issue under all three rules. The rules nevertheless predict different trajectories. A binary consensus count at round 195 would miss that difference. At the fitted shift, even a small residual bias toward trust changes the trajectory substantially. Use the held-out field estimates when interpreting any future populations.

## Reproduction

Use Python 3.10+, NumPy and SciPy. Run from this folder.

~~~sh
python3 -B -m unittest -v test_calibration
python3 -B archive.py --check
python3 -B forecast.py --check
python3 -B run.py status
~~~

The tests use temporary synthetic replies for the collection and resume checks. The historical extraction also supports `python3 -B archive.py --original --check` in the original working archive, with llm-coupled-dynamics/notebooks/local_messages.csv and local_pairs.csv, submissions/icml/analysis/luna/measurements.json, and llm-opinion-modulation/data/rows/opinion.jsonl.

### Live Haiku collection

Run the following on a machine with network access and Claude Code authenticated for claude-haiku-5-5. It requests 360 calibration responses and, only if six levels of the required signs exist, 160 held-out responses. It makes no population calls. A rerun resumes from verified receipts. Create a file named .pause in this folder to stop future batches.

~~~sh
python3 -B run.py run --workers 4
~~~

The ignored live/arguments directory holds individual receipts, per-topic contrasts and fitted estimates for completed phases. If the held-out check passes, assignment.csv maps each of 7,800 directed links to a record using one-based agent identifiers. Use calibration.prompt with zero-based indices and the assigned correct count. The optional `--mode votes` experiment has its own directory and call budget. Changing the message from an argument to a bare vote may change the fitted opinion parameters, so interpret this arm separately.
