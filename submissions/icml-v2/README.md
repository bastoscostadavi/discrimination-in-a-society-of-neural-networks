# From LLM Agreeableness to Multi-Agent Consensus

[Read the manuscript](main.pdf) · [LaTeX entry point](main.tex) · [Experiments and data](../../experiments/icml-v2/) · [Earlier ICML version](../icml/)

We estimate initial trust, agreeableness and an update rate from individual opinion changes in the first 78 rounds of three populations per LLM. We freeze the parameters and forecast two other populations per LLM from their initial ratings and schedules alone. The model predicts Haiku's consensus and Luna's persistent dissent, but underestimates Haiku's early convergence and Luna's eventual agreement.

Figure 5 compares these autonomous forecasts with the held-out discussions. Its theory panel shows the joint effect of trust and agreeableness on 100 fresh seeds. Appendix J reports the individual fits and tests how results change when the objective is the population trajectory itself.

## Evidence and scope

| Manuscript | Sources |
|---|---|
| Sections 2 and 6, Appendices D and E | [Matched schedules and one-issue pilot](../../experiments/icml-v2/populations/), [individual responses](../../experiments/icml-v2/responses/) and [original archive](../icml/analysis/) |
| Sections 3–5, Appendices A–C | [Split-shift proof, integrations and vector grid](../../experiments/icml-v2/channels/) and [original crossover and transfer simulations](../icml/analysis/onset/) |
| Sections 6–7, Appendix F | [History permutations](../../experiments/icml-v2/history/) and [paired test design](../../experiments/icml-v2/cross-topic/PLAN.md) |
| Figure 5 and Appendix J | [Population fits, phase diagram and replication](../../experiments/icml-v2/rate/) |
| Appendices G–I | Bayesian update, symmetry proofs and the group experiment retained from the [previous paper](../icml/) |

The cross-topic predictions are prospective. The pilot has 193 first responses and no paired continuations. A live study would require 47 additional first responses and 480 continuations. Its instructions are [kept separately](../../experiments/icml-v2/cross-topic/README.md) from the offline analyses. The paper makes no estimate of a paired speaker effect.

## Build and check

Run the following commands in this folder. Building uses latexmk, pdfLaTeX and BibTeX with the bundled style. Verification also needs Python 3 and Poppler's pdftotext.

```sh
make paper
make check
```

The LaTeX sources, bibliography, figures and style files suffice to compile the PDF. The check also reads the sibling experiment archives. It verifies key table entries and contrasts, compares the two new figure files byte for byte, checks page boundaries and flags unresolved references, missing characters and overfull boxes. To check all five portable experiment modules, run this separate command.

```sh
python3 -B ../../experiments/icml-v2/verify.py
```

Figures 1 and 2 and the group and polarization illustrations reuse the earlier paper's PDFs. To redraw Figure 3 from the earlier simulation tables, run `python3 -B figures/transfer.py`. The [channel](../../experiments/icml-v2/channels/README.md) and [population](../../experiments/icml-v2/populations/README.md) scripts render Figures 4 and 5. If regenerating either figure, copy the resulting `channels.pdf` or `matched.pdf` into `figures/` and run `make check` again.
