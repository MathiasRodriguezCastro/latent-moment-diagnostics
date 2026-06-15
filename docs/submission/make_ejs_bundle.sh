#!/usr/bin/env bash
# Build the EJS (imsart) submission bundle: a self-contained zip ready to upload.
# Recompiles paper_ejs (pdflatex+bibtex+pdflatex+pdflatex), then zips the source files,
# the .bbl (EJS does not run BibTeX), the figures, the IMS class files and the PDF.
# Verifies the bundle compiles standalone from the .bbl alone (no bibtex).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"      # docs/submission
DOCS="$(cd "$HERE/.." && pwd)"             # docs
OUT="$HERE/ejs_submission.zip"
FIGS="F1_colapso F2_no_colapso F3_fase F4_regla F5_nsw F7_inferencia F8_residuos"  # F6_bounds no se usa en el .tex

cd "$DOCS"
echo "### Compilando paper_ejs (genera .bbl + .pdf) ###"
pdflatex -interaction=nonstopmode -halt-on-error paper_ejs.tex >/dev/null
bibtex paper_ejs >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error paper_ejs.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error paper_ejs.tex >/dev/null

echo "### Armando el bundle ###"
STAGE="$(mktemp -d)"
mkdir -p "$STAGE/figuras"
cp paper_ejs.tex paper_ejs.bbl references.bib imsart.cls imsart.sty imsart-nameyear.bst paper_ejs.pdf "$STAGE/"
for f in $FIGS; do cp "figuras/$f.png" "$STAGE/figuras/"; done

echo "### Verificando que compile SOLO desde el .bbl (sin bibtex, como EJS) ###"
( cd "$STAGE" && rm -f paper_ejs.pdf \
  && pdflatex -interaction=nonstopmode -halt-on-error paper_ejs.tex >/dev/null \
  && pdflatex -interaction=nonstopmode -halt-on-error paper_ejs.tex >/dev/null )
cp paper_ejs.pdf "$STAGE/"   # restaurar el PDF de la corrida completa
rm -f "$STAGE"/paper_ejs.{aux,log,out,blg}

rm -f "$OUT"
( cd "$STAGE" && zip -r -q "$OUT" . )
rm -rf "$STAGE"
echo "### Listo: $OUT ###"
unzip -l "$OUT" | tail -3
