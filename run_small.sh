#!/usr/bin/env bash
# Corrida RÁPIDA (~5-10 min): tests + todos los experimentos con R reducido.
# Verifica que el pipeline funciona; los números NO son los titulares.
# IMPORTANTE: escribe SÓLO a results/_smoke/ — no toca docs/figuras/ ni
# results/frozen/ (esos son los artefactos titulares de run_full.sh).
set -e
cd "$(dirname "$0")"
OUT=results/_smoke
mkdir -p "$OUT"

echo "### Tests (pytest) ###"
python3 -m pytest -q -p no:warnings

echo; echo "### Colapso (C1) + figuras F1–F3,F8 ###"
python3 -m estimadores_po.experimentos.estudio_colapso --R 40 --salida "$OUT/estudio_colapso.csv"
python3 -m estimadores_po.experimentos.figuras --csv "$OUT/estudio_colapso.csv" --dir "$OUT"

echo; echo "### Regla C2 + figura F4 ###"
python3 -m estimadores_po.experimentos.estudio_c2 --R 40 --dir "$OUT"

echo; echo "### Inferencia C3 + figura F7 ###"
python3 -m estimadores_po.experimentos.inferencia_c3 --R 40 --B 49 --dir "$OUT"

echo; echo "### Bounds (F6) ###"
python3 -m estimadores_po.experimentos.experimento_bounds --R 40 --dir "$OUT"

echo; echo "### Caso real NSW + figura F5 ###"
python3 -m estimadores_po.experimentos.caso_nsw --R 40 --dir "$OUT"

echo; echo "### Robustez de ρ̂ (ρ0 vs ρ̂; A aleatoria/sobreidentificada) ###"
python3 -m estimadores_po.experimentos.robustez_rho --R 40 --salida "$OUT/robustez_rho.csv"

echo; echo "### Listo. Salidas de verificación en $OUT/ (los titulares: run_full.sh). ###"
