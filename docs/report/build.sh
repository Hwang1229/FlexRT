#!/bin/sh
# builds report.pdf (pdflatex + bibtex)
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error report.tex > /dev/null
bibtex report > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error report.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error report.tex > /dev/null
echo "wrote report.pdf"
