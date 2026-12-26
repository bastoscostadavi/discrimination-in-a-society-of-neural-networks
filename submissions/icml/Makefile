.PHONY: paper figures check clean
paper:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex

figures:
	python3 analysis/phase/plot.py
	python3 analysis/populations/plot.py
	python3 analysis/validation.py

check:
	python3 analysis/check.py
	python3 analysis/calibration/verify.py
	python3 analysis/luna/check.py

clean:
	latexmk -c main.tex
