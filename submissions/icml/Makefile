PYTHON ?= python3
.PHONY: paper figures check simulate clean
paper:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex

figures:
	$(PYTHON) -B analysis/agreeableness/run.py
	$(PYTHON) -B analysis/onset/plot.py
	$(PYTHON) -B analysis/populations/plot.py
	$(PYTHON) -B analysis/phase/plot.py
	$(PYTHON) -B analysis/validation.py

check:
	$(PYTHON) -B analysis/contact/check.py
	$(PYTHON) -B analysis/onset/check_flow.py
	$(PYTHON) -B analysis/onset/summary.py
	$(PYTHON) -B analysis/onset/agendas.py --check
	$(PYTHON) -B analysis/onset/separate.py --check
	$(PYTHON) -B analysis/agreeableness/run.py --check
	$(PYTHON) -B analysis/check.py
	$(PYTHON) -B analysis/calibration/verify.py
	$(PYTHON) -B analysis/luna/check.py

simulate:
	$(PYTHON) -B analysis/onset/simulate.py
	$(PYTHON) -B analysis/onset/agendas.py
	$(PYTHON) -B analysis/onset/separate.py

clean:
	latexmk -c main.tex
