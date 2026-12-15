# Build the CryptoJEPA paper.
# Requires pdflatex + bibtex (TeX Live) or latexmk; tested with TeX Live 2025.
LATEX  = pdflatex
BIBTEX = bibtex
TEX    = main.tex
SECTIONS = $(wildcard sections/*.tex)

.PHONY: all latexmk clean

all: main.pdf

main.pdf: $(TEX) references.bib $(SECTIONS)
	$(LATEX) -interaction=nonstopmode -halt-on-error $(TEX)
	$(BIBTEX) main
	$(LATEX) -interaction=nonstopmode -halt-on-error $(TEX)
	$(LATEX) -interaction=nonstopmode -halt-on-error $(TEX)

latexmk:
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(TEX)

clean:
	-rm -f main.aux main.bbl main.blg main.log main.out main.toc \
	       main.fls main.fdb_latexmk main.synctex.gz
