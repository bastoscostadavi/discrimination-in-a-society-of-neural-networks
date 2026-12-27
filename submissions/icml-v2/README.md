# From LLM Agreeableness to Multi-Agent Consensus

[Eight-page main text](icml-v2.pdf) · [Complete manuscript with references and appendices](main.pdf) · [LaTeX entry point](main.tex) · [Experiments and data](../../experiments/icml-v2/) · [Earlier ICML version](../icml/)

We estimate initial trust, agreeableness and an update rate from individual opinion changes in the first 78 rounds of three populations per LLM. We freeze the parameters and forecast two other populations per LLM from their initial ratings and schedules alone. The model predicts Haiku's consensus and Luna's persistent dissent, but underestimates Haiku's early convergence and Luna's eventual agreement.

## How the figures build the argument

| Main figure | Question | What the figure measures |
|---|---|---|
| [1. Phase diagram](figures/phase_vectors.pdf) | Where do the response fits place the populations? | Mean opinion overlap across initial distrust and agreeableness at unit gain, with projected opinions and directed trust profiles from two simulated societies |
| [2. Vote structure](figures/vote_structure.pdf) | Can identical vote margins hide opposing camps? | Vote alignment M and cross-issue camp structure B before and after shuffling each issue independently, with all five observed populations per model |
| [3. Forecasts](figures/forecast_order.pdf) | How much of collective behavior follows from individual updates? | First-encounter responses, switches near the voting threshold and autonomous alignment in two held-out populations per model |

The [figure sources and outputs](../../experiments/icml-v2/rate/atlas/) include the shared inputs to the plotting script, simulation protocol and reproduction commands. The reference map describes late-time simulated order. Only the held-out forecast uses the LLM schedules and fitted rates. Appendix J compares the microscopic objective with direct fits of collective trajectories. Appendix K derives the permutation baseline and explains the projections.

## Evidence and scope

| Manuscript | Sources |
|---|---|
| Sections 2 and 5, Appendices D and E | [Matched schedules and one-issue pilot](../../experiments/icml-v2/populations/), [individual responses](../../experiments/icml-v2/responses/) and [original archive](../icml/analysis/) |
| Sections 3, 4 and 6, Appendices A–C | [Split-shift proof, integrations and vector grid](../../experiments/icml-v2/channels/) and [original crossover and transfer simulations](../icml/analysis/onset/) |
| Section 7, Appendix F | [History permutations](../../experiments/icml-v2/history/) and [paired test design](../../experiments/icml-v2/cross-topic/PLAN.md) |
| Figures 1–3 and Appendices J–K | [Population fits, phase diagram and replication](../../experiments/icml-v2/rate/) |
| Appendices G–I | Bayesian update, symmetry proofs and the group experiment retained from the [previous paper](../icml/) |

The cross-topic predictions are prospective. The pilot has 193 first responses and no paired continuations. A live study would require 47 additional first responses and 480 continuations. Its instructions are [kept separately](../../experiments/icml-v2/cross-topic/README.md) from the offline analyses. The paper makes no estimate of a paired speaker effect.

## Build and check

Run these commands in this folder. Building the complete manuscript uses latexmk, pdfLaTeX, BibTeX and the bundled style. The excerpt target requires pdfjam. The checks require Python 3, Poppler and the experiment archives.

```sh
make paper
make check
python3 -B ../../experiments/icml-v2/rate/atlas/check.py
```

The check target builds the eight-page excerpt and verifies that its text matches pages 1–8 of the full paper. It checks the title and abstract opening against the earlier ICML draft, page boundaries, figure files and numbering, selected table entries, order parameters and held-out results. It also flags unresolved references, missing characters and overfull boxes.

For the appendix plots, see the [original analysis](../icml/analysis/), [transfer script](figures/transfer.py), [channel tests](../../experiments/icml-v2/channels/), [matched populations](../../experiments/icml-v2/populations/) and [rate fits](../../experiments/icml-v2/rate/).
