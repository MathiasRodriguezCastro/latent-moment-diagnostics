#!/usr/bin/env bash
# Corrida COMPLETA con los R titulares del paper (lento: puede tardar bastante).
# Genera los números de docs/paper.tex y RESULTADOS.md. Para una verificación
# rápida usar run_small.sh; para sólo regenerar figuras/tablas, reproduce_paper.sh.
set -e
cd "$(dirname "$0")"

echo "### Tests (pytest) ###"
python3 -m pytest -q -p no:warnings

echo; echo "### Colapso (C1) R=150 + figuras ###"
python3 -m estimadores_po.experimentos.estudio_colapso --R 150
python3 -m estimadores_po.experimentos.figuras

echo; echo "### Regla C2 R=120 ###"
python3 -m estimadores_po.experimentos.estudio_c2 --R 120

echo; echo "### Inferencia C3 R=100 ###"
python3 -m estimadores_po.experimentos.inferencia_c3 --R 100 --B 60

echo; echo "### Bounds R=100 ###"
python3 -m estimadores_po.experimentos.experimento_bounds --R 100

echo; echo "### Caso real NSW R=60 ###"
python3 -m estimadores_po.experimentos.caso_nsw --R 60

echo; echo "### Robustez de ρ̂ R=120 (congela results/frozen/robustez_rho.csv) ###"
python3 -m estimadores_po.experimentos.robustez_rho --R 120

echo; echo "### Validación numérica de la teoría (Proposición) ###"
python3 -m estimadores_po.experimentos.validacion_teoria --R 400

echo; echo "### Listo. ###"
