.PHONY: paper clean check
paper:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex

clean:
	latexmk -c main.tex

check: paper
	python3 -B check.py
