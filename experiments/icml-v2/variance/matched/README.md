# What could the 195-round experiment detect?

We ran the [orthogonal-issue simulator](../../populations/compare.py) from each of the five archived sets of initial opinions, using its schedule of partners and topics. Each agent hears one message per round. The first 39 rounds contain one meeting per directed pair. There are five such cycles in 195 rounds. Consensus requires at least 36 votes for one side on each of the five issues. A neutral rating contributes to neither side.

At the reference shared shift of 0.792, the effect of the prior on the timing of consensus is visible in the following model forecasts.

| Initial raw distrust | Mean majority at 195 | Consensus at 195 | At 390 | At 585 |
|---|---:|---:|---:|---:|
| Uniform, SD 0.058627 | 80.11% | 0/200 | 195/200 | 200/200 |
| Uniform, SD 0.577350 | 74.31% | 0/200 | 162/200 | 196/200 |
| Centered two-record mixture | 80.11% | 0/200 | 198/200 | 200/200 |
| Two records with fitted mean +0.018849 | 77.93% | 0/200 | 198/200 | 200/200 |

The first block is the original 195-round schedule. After inspecting those results we repeated it exactly, preserving each agent's evolving state across repetitions. The later rounds are extrapolations. Under both narrow uniform and fitted two-record priors the zero-shift control reached consensus in 0 of 200 runs at round 585. In a real population, behaviors could change with repeated arguments, and the model has no memory limit.

## Design and interpretation

The [initial sweep](summary.csv) varies uniform raw distrust SD and the shared shift. It uses 40 nested draws of directed links for each layout, with one deterministic run per layout at SD zero. The same quantile selects each link across priors. The two-point priors assign +0.065252 with probability 0.614831 and −0.055223 otherwise, with or without subtracting the expectation. Both have SD 0.0586274. These are estimates from the [Luna first encounters](../../initial-trust/luna/README.md).

At round 195 no condition in this grid met consensus in any run. This includes settings where individual issues already have strong majorities. [By-layout results](by_layout.csv) report both measures. The [extension](extended.csv) uses four prior choices and four shifts up to 1,950 rounds. Counts are nested in five layouts. They describe the chosen layouts and draws, with no claim of 200 independent agendas. Both the layout design and the interaction protocol differ from the random-direction sweep.

## Reproduction

Run from this directory. Omitting `--check` writes the CSVs. The first script checks all 12 matching conditions in [forecast.csv](../../initial-trust/forecast.csv), including the zero-spread control. The second verifies the first block for all 80 combinations of layout, shift and prior.

```sh
python3 -B phase.py --check
python3 -B extend.py --check
```
