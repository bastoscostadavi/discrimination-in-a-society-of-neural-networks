# Matched Luna population forecast

This archive uses draw 0 from the raw two-record prior in `variance/matched/phase.py`. It keeps the five layouts from `populations/compare.py` and repeats each 195-round schedule three times with evolving states. Checkpoints run from round 0 through 585 in 39-round steps. The CSV contains each layout and the five-layout average for four update conditions.

The aggregate majority is the average of the per-layout majority fractions. Consensus counts are out of five layout runs. Consensus requires at least 36 of 40 agents on one side for every issue.

| Update condition | Round 195 majority | Round 390 majority | Round 585 majority | Consensus at 585 |
|---|---:|---:|---:|---:|
| Shared shift 0 | 56.0% | 55.7% | 55.1% | 0/5 |
| Shared shift 0.791964 | 77.7% | 100.0% | 100.0% | 5/5 |
| Opinion shift only | 55.7% | 55.9% | 55.5% | 0/5 |
| Trust shift only | 85.1% | 100.0% | 100.0% | 5/5 |

For model tracking, the clearest contrasts are shared shift versus zero shift, and trust-only versus opinion-only. The trust shift drives strong majorities by round 195 and consensus by round 390. The opinion shift stays near the zero-shift control through round 585. The shared shift also reaches consensus by round 390. These are forecasts from one prior draw on five archived layouts. They do not extrapolate to a real Luna population.

Run from the project root to check the archive.

```sh
python3 -B experiments/icml-v2/luna-population/forecast.py --check
```
