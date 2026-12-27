# Luna with a private track record for each new speaker

The [eight-agent study](small/results/README.md) is complete. Luna retained every initial vote over 175 rounds and 1,400 messages. The earlier large batch is paused. Its observations and the separate manual pilot do not enter the small society.

## Small experiment

The [horizon analysis](small/HORIZON.md) assesses whether 105 rounds are enough and provides an optional continuation of the same society to 175. See the [small study plan](small/PLAN.md), [model forecasts](small/forecast.csv) and [runner](small/run.py). The schedule was chosen after comparing the model forecasts for four sizes. This one society is a discriminating example, not an estimate of how often consensus occurs. The initial SD of the model's link values is about 0.059. Luna sees only the assigned record on first contact. Its effective initial distrust might differ from the calibration.

The following command from the project root runs the full 175 rounds on an authenticated Mac and reuses any saved responses. It uses up to eight concurrent sessions. One isolated GPT-6 Luna session processes each incoming message. The first call tests the connection before the remaining calls are scheduled. The output is a checkpoint after every eight accepted replies.

```sh
caffeinate -i python3 -B experiments/icml-v2/luna-population/small/longer.py run
```

Running the same script with `verify` replays the local receipts without making calls. The first 105 rounds use `small/.pause` and the continuation uses `small/extension/.pause` to stop after a complete round. When ready to resume, remove that file and repeat the run command. The large experiment has its own independent pause file. No switch is needed between rounds 35, 70 and 105.

The ignored directories `small/live/` and `small/extension/live/` contain the local SQLite archive, per-round metrics and current progress. The command validates response format, model command, prompt, thread identity, completion events and hashes before replay. It refuses a different design fingerprint or concurrent writer. A valid reply from a partially collected round is reused. Only completed rounds affect opinions.

## Earlier observations

- The [original five-society protocol](PLAN.md) was stopped at round 3 for all five layouts when the scope was reduced. [paused.csv](paused.csv) preserves all 600 valid replies. The mean majority was 57.1% at the start and 57.0% at the pause. There were no return encounters. The 195, 390 and 585 entries in [forecast.csv](forecast.csv) are model projections only.
- A separate isolated-subagent feasibility check produced [40 first messages](pilot/first.csv) for the first round of layout 0 and [54 of 80 planned follow-ups](pilot/second.csv). The latter are deliberately incomplete. No inference is drawn from the partial comparison. Each fresh GPT-6 Luna subagent received a file-reading instruction in the same format as the [calibration](../initial-trust/luna/README.md). The VIEW and TRUST values were transcribed manually. No API receipts exist for these subagent observations. [panel.py](pilot/panel.py) recovers the randomized prompts.

## Offline verification

Run from this directory with NumPy, SciPy and pytest. The database tests use only temporary synthetic responses. The commands never launch model sessions.

```sh
python3 -B -m pytest -q test_design.py test_collect.py
python3 -B forecast.py --check
python3 -B archive.py
python3 -B small/run.py check
(cd small && python3 -B -m unittest -v test_small)
```
