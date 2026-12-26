# From LLM Agreeableness to Multi-Agent Consensus

Open `main.pdf` to read the ICML draft and `main.tex` to edit it. The manuscript, figures, cached numerical results and analysis scripts are self-contained.

## Reading guide

- Sections 1 and 2 open with the population experiments. Figure 1 shows how individual agreeableness predicts consensus. Figure 2 compares agreement on five issues with the direction of the vote on standing meetings.
- Sections 3 and 4 explain polarization under symmetric priors and introduce agreeableness. Appendix A proves the first-exchange result.
- Section 5 derives the consensus threshold and tests it in the full model. Figures 1 and 3 compare the reduction to simulations. Table 1 separates trust learning from opinion updates. Appendices B and C give the analytical and numerical details.
- Section 6 estimates agreeableness from 36 isolated exchanges and tests it against separate Haiku populations. Figure 4 shows one-step predictions. Section 7 introduces group bias and the two-parameter phase diagram in Figure 5. The 252-exchange sensitivity analysis includes the original 36 exchanges.
- Sections 8 and 9 discuss the timing of consensus, the limits of the current experiments and a test of trust across topics.

## Updating the LLM experiments

The population protocol, Figure 2 and results are in `sections/populations.tex` and `appendices/populations.tex`. Figure 1 floats from `sections/introduction.tex`. The individual fit and population test are in `sections/calibration.tex`, with the group-cue analysis in `sections/groups.tex` and `appendices/calibration.tex`. The group fit has its own trust parameters. Keep its estimates separate from the isolated no-label fit.

If the no-label estimate changes, update the marked operating point in Figure 1, the matched simulations in Table 1 and the numerical example in Section 4 along with the experimental text. The threshold derivation is independent of the LLM fit.

The reduction assumes one common axis of disagreement, rapid saturation of trust, fixed opinion susceptibility and continuous mean drift. Its large-population majority fraction is Φ(a√(2P)) for P orthogonal issues and random initial opinions. A fixed consensus criterion becomes sharp with increasing population size even though the majority fraction is smooth. The full model tests this prediction with random unit issue directions and evolving trust and covariances.

## Build and verify

Run these commands from `submissions/icml`. The PDF build needs only a TeX installation with latexmk, pdfLaTeX, BibTeX, fvextra and the packages used in `main.tex`. The style, bibliography and all figure PDFs are included. In Overleaf, import the folder and choose `main.tex`.

```sh
make paper
make check
make figures
make paper
```

- `make paper` compiles the manuscript. `make clean` removes LaTeX auxiliary files and keeps the PDF.
- `make check` uses Python 3, NumPy, SciPy and Matplotlib to test the analytical results, cached simulation tables, calibration, held-out predictions and sensitivity analyses. It does not regenerate the simulation grids.
- `make figures` refits the individual responses, rewrites the corresponding numerical summaries, and regenerates the main figures and the appendix placement and validation plots from the included data. Run `make paper` again to include any changes.

## Reproduce the numerical work

- `analysis/contact/check.py` evaluates the first-exchange probabilities and compares them with direct integration of the update rule.
- `analysis/onset/law.py` evaluates the finite-population law, including tied starts. `check_flow.py` integrates the reduced equations independently. `summary.py` checks the law by sampling random starts and reports full-model midpoints, widths, bootstrap errors and the matched interventions.
- `analysis/onset/plot.py` generates `figures/analytical.pdf`, its PNG preview, `figures/crossover.pdf` and `figures/transfer.pdf`. The predicted curves require no simulations. The vector illustrations and comparison points use the cached data.
- `analysis/onset/simulate.py` builds the vector kernel in a temporary directory. `sizes.csv` varies population size. `issues.csv` and `test.csv` vary the number of issues. `matched.csv` and `single.csv` use the shift calibrated on the no-label probes. `channels.csv` splits the shift applied to trust (column `a`) from that applied to opinions (column `a_opinion`). Equal shifts reproduce the ordinary vector kernel. Each CSV contains checkpoints of the same runs.
- `analysis/onset/agendas.py` compares shared and issue-specific trust under identical initial conditions and schedules, including longer runs with separate assessments. `analysis/onset/separate.py` expands the grid and saves the majority fraction on each issue. Both drivers accept `--check` to verify cached outputs.
- `analysis/slice/replicates.csv` supplies the existing five-issue sweep with 40 agents and 40 seeds. The larger no-label estimate in that grid comes from the joint fit in the appendix. The main figures use the new no-label estimate from `analysis/agreeableness/fits.json`.
- `analysis/agreeableness` documents the individual-response fit, its five topic omissions and the evaluation on 39,000 population updates. `analysis/populations` contains majority counts by issue, run and round. `analysis/calibration`, `analysis/luna`, `analysis/camps` and `analysis/phase` contain the appendix data and checks.

A full rerun of the new vector simulations requires a C++ compiler and can take several minutes. It overwrites the corresponding caches. To rerun only part of the design, pass one or more names to the simulator, for example `python3 -B analysis/onset/simulate.py matched single`. The following sequence regenerates all new designs and then verifies the results.

```sh
make simulate
make check
make figures
make paper
```

To regenerate the earlier five-issue sweep and initial-trust controls, first compile the kernel as described in `analysis/phase/README.md`. Then run `python3 -B analysis/slice/repeat.py` and `python3 -B analysis/slice/trust.py`. Long trajectories can vary with compiler and numerical libraries. No script calls an LLM or requires credentials.

## Scope

The LLM observations are archived. The simulations test the Bayesian model. The historical local-response and bias-prevalence studies include rendered figures, with the original provider logs, conversation archive and launchers outside this bundle. The manuscript is an anonymous review draft. The local ICML style has an older event location in the unused camera-ready branch. Verify the final conference package and disclosure before submission.
