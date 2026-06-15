#!/usr/bin/env bash
# Regenera EXACTAMENTE las figuras y tablas de docs/paper.tex (R titulares) y luego
# compila el PDF. Salidas: figuras en docs/figuras/ (F1–F8), CSV en results/ y
# results/frozen/, PDF en docs/paper.pdf.
set -e
cd "$(dirname "$0")"

echo "### Figuras/tablas del paper (R titulares) ###"
python3 -m estimadores_po.experimentos.estudio_colapso --R 150     # F1, Tab.1, descomposición
python3 -m estimadores_po.experimentos.figuras                     # F1,F2,F3,F8
python3 -m estimadores_po.experimentos.estudio_c2 --R 120          # Tab.2 (AUC), F4
python3 -m estimadores_po.experimentos.caso_nsw --R 60             # F5 (NSW)
python3 -m estimadores_po.experimentos.experimento_bounds --R 100  # F6 (bounds)
python3 -m estimadores_po.experimentos.inferencia_c3 --R 100 --B 60  # F7 (inferencia)
python3 -m estimadores_po.experimentos.robustez_rho --R 120        # §6.5 (ρ0 vs ρ̂; A robusta)

echo; echo "### Compilando manuscritos (EN = envío; ES = borrador) ###"
cd docs
for p in paper_ejs paper_en paper; do
  pdflatex -interaction=nonstopmode -halt-on-error "$p.tex" >/dev/null
  bibtex "$p" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$p.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$p.tex" >/dev/null
done
echo "### Listo: docs/paper_ejs.pdf (envío EJS), docs/paper_en.pdf (preview) y docs/paper.pdf ###"
