#!/usr/bin/env bash
# Reproduce todos los experimentos del proyecto (R reducido para velocidad, ~5 min).
# Para los números de RESULTADOS.md, subir los --R.
set -e
cd "$(dirname "$0")"

echo "### Suite de tests ###"
python3 -m pytest -q -p no:warnings

echo; echo "### M0: smoke binario (A oráculo) ###"
python3 -m estimadores_po.experimentos.runner --R 50 --B 49

echo; echo "### C1: colapso de ρ̂ (n,δ) ###"
python3 -m estimadores_po.experimentos.experimento_proxy --R 200 --sin-bootstrap

echo; echo "### C2: regla diagnóstica accionable ###"
python3 -m estimadores_po.experimentos.diagnostico_c2 --R 150

echo; echo "### C3: bootstrap vs subsampling vs bayes + figura F7 ###"
python3 -m estimadores_po.experimentos.inferencia_c3 --R 100 --B 60

echo; echo "### Validación numérica de la teoría (Proposición) ###"
python3 -m estimadores_po.experimentos.validacion_teoria --R 400

echo; echo "### Generalización: ρ̂ con L=K² tipos ###"
python3 -m estimadores_po.experimentos.experimento_multivaluado --R 120

echo; echo "### Bounds (§9) como fallback de C2 ###"
python3 -m estimadores_po.experimentos.experimento_bounds --R 100

echo; echo "### Experimento 8: ablation de regularización (data-driven vs oráculo) ###"
python3 -m estimadores_po.experimentos.experimento_ablation --R 50

echo; echo "### ρ̂ en non-compliance (Kawakami) — lento, sweep chico ###"
python3 -m estimadores_po.experimentos.experimento_nc_rho --R 12

echo; echo "### RESULTADO CENTRAL: ley de colapso (96 configs) + figuras ###"
python3 -m estimadores_po.experimentos.estudio_colapso --R 150
python3 -m estimadores_po.experimentos.figuras
echo; echo "### C2 riguroso: AUC con CI + figura F4 ###"
python3 -m estimadores_po.experimentos.estudio_c2 --R 120

echo; echo "### Aplicación a datos reales: el diagnóstico sobre el NSW + figura F5 ###"
python3 -m estimadores_po.experimentos.caso_nsw --R 60

echo; echo "### Listo. Figuras F1–F6 en docs/figuras/. Ver RESULTADOS.md para la interpretación. ###"
