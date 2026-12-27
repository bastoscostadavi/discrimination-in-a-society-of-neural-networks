.PHONY: paper clean check excerpt
paper:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error main.tex

clean:
	latexmk -c main.tex

excerpt: paper
	pdfjam --quiet --paper letterpaper --outfile icml-v2.pdf main.pdf 1-8

check: excerpt
	python3 -B check.py
