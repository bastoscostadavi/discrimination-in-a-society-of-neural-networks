# From LLM Agreeableness to Multi-Agent Consensus

This folder contains the anonymous ICML manuscript. Open main.pdf to read it or start with main.tex to edit it. The main sections and appendices are separate TeX files. The figures, bibliography, ICML style and bibliography style are local. The LaTeX build needs no other project, network access, model credentials or Python environment.

## Build the paper

Run this command in the icml folder with a standard TeX Live installation including latexmk, pdfLaTeX, BibTeX, fvextra and the usual LaTeX packages.

    latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex

Alternatively run make paper. Use make clean to remove auxiliary files while keeping main.pdf. In Overleaf, import the folder and select main.tex as the main document.

## Reproduce the central figures and checks

All four main-text figures ship as PDFs. The optional analysis uses Python 3 with NumPy, SciPy and Matplotlib. Run make figures to rebuild the figures from the included data. Run make check to verify the reported bounds, placements, control counts, Haiku predictions and assigned-trust Luna analysis.

- analysis/phase contains the two phase grids, four representative populations, full-precision positions and the vector simulator. Its README explains the optional C++ build, independent fitted-point check and grid regeneration.
- analysis/populations/counts.csv gives support and opposition on each issue by model, seed and round. Undecided agents remain in the denominator. The plot script verifies the majority and unanimity statistics.
- analysis/calibration contains isolated probe inputs and outcomes, 40,350 numerical Haiku exchanges, the scalar response model, copying baselines, sensitivity tests and complete rollouts. Its README lists the separate refitting commands.
- analysis/validation.py compares predictions with the 39,000 large-population Haiku updates and plots majority share versus agreeableness at three horizons.
- analysis/slice contains the matched 40-seed runs and the initial trust control. Run python3 analysis/slice/show.py to summarize the cached data. To rerun the simulations, compile the shared kernel in analysis/phase as documented there. Then run python3 analysis/slice/repeat.py and python3 analysis/slice/trust.py from this folder.
- analysis/camps gives the numerical summaries for 100 populations at each of two larger sizes. analysis/luna contains the controlled prior-trust data, including matched silent responses, and a script that verifies the fits from the numerical records.

## Scope

This is a standalone manuscript and analysis bundle. It includes rendered figures for the earlier local-response and prevalence studies. The original provider logs, raw conversation archive, inference launchers and the full codebase for the historical appendix experiments are outside this bundle. No analysis command launches language models.

The scalar response model and the full vector simulation answer different questions. Only the fitted shifts transfer between them. The population checks use previously archived trajectories. The sensitivity analyses and baseline comparisons are retrospective. An intervention that varies agreeableness independently of trust remains future work.

The source is set to anonymous review mode. The supplied local ICML 2027 style has an older event location in its unused camera-ready branch. Check against the conference style package before submission and review the disclosure and new analytical results. The compiled manuscript is the review PDF. This editable folder is not a submission of supplementary materials.
