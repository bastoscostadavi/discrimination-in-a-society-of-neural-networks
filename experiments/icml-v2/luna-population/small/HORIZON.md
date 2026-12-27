# Is 105 rounds enough?

**For an exploratory comparison of mean agreement, yes. For testing unanimity, 175 rounds is a more reliable endpoint.** This check concerns forecasts from the model on matched inputs. It does not measure statistical power under unknown Luna response noise.

The chosen eight-agent schedule reaches unanimity for the first time at round 103 with the reference shift. At round 105 the run has held unanimity for only three rounds. At zero shift it is far from unanimous. We selected this size after looking at four theoretical trajectories, so we checked generality on 1,000 new layouts (seeds 1 to 1,000). Each layout redraws the initial views, partners, issues and directed cues. It is held fixed across shifts. All layouts have eight agents, five issues and 40 seven-round cycles. Each pair meets once per cycle in each direction.

| Round | Mean majority, a = 0 | Mean majority, a = 0.792 | Unanimous, a = 0 | Unanimous, a = 0.792 | Unanimous all last seven rounds, a = 0.792 |
|---|---:|---:|---:|---:|---:|
| 70 | 63.5% | 82.1% | 0% | 1.3% | 0.2% |
| 105 | 63.4% | 94.7% | 0% | 36.0% | 27.7% |
| 140 | 63.3% | 98.6% | 0.1% | 76.5% | 70.8% |
| 175 | 63.4% | 99.7% | 0.1% | 94.4% | 92.5% |
| 210 | 63.4% | 99.9% | 0.1% | 98.5% | 97.9% |

With eight agents, seven votes constitute only 87.5%. The 90% criterion therefore requires all 40 agent–issue votes to align with their respective issue majorities. Mean majority retains gradual changes. At round 105 the mean majority differs by at least 20 percentage points in 932 of the 1,000 paired layouts. An exploratory threshold of 80% mean majority is reached in 982 reference-shift and 34 zero-shift layouts at that round. This diagnostic was selected during analysis.

At round 175 the unanimity fraction is 59.0% under a shift of 0.50 and 13.9% at 0.30. Failure to reach unanimity would be weak evidence against a smaller positive shift. One society also cannot identify a unique trust mechanism or estimate the frequency of consensus across populations.

## An optional longer run of the same society

Keep round 105 as a checkpoint. The optional 175-round study requires 1,400 accepted replies in total. This adds 560 replies to the original pilot. The reference forecasts and the decision to compare horizons precede any new small-society observations. The additional ten cycles use the original schedule generator, all past messages and the latest trust ratings. There is no outcome-based stopping.

From this directory use `python3 -B longer.py run` to run through 175 from scratch or after the original checkpoint. Only one process should run at a time. The original archive is verified and preserved. The extension database receives the first 840 verified receipts without dispatching those calls again. The check `python3 -B longer.py verify` uses both archives. The original pause file in this folder controls the first 105 rounds. The file `extension/.pause` controls further rounds.

[All horizon checks](horizon.csv) include the chosen layout as a separate row for each setting. [Full model forecasts](extension/forecast.csv) show the exact small layout through round 175. To repeat the numerical checks and synthetic restart test without making model calls, use the following commands.

```sh
python3 -B horizon.py --check
python3 -B longer.py check
python3 -B -m unittest -v test_longer test_small
```
