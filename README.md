# estimadores_po

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20692879.svg)](https://doi.org/10.5281/zenodo.20692879)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Evaluación finito-muestral de estimadores de **probabilidades conjuntas de resultados
potenciales** `π_{ab} = P{Y(1)=a, Y(0)=b}`.

Objetivo del proyecto: separar dos modos de falla (sparsity vs. identificación débil),
predecirlos con un escalar computable `ρ̂` (C1), convertirlo en diagnóstico accionable (C2) y
corregir la inferencia en la frontera del simplex (C3).

## Estado

Paquete completo y el paper escrito (`docs/paper_ejs.tex`, formato EJS/imsart; compila con `pdflatex`+`bibtex`). Resultados:
ley de colapso `RMSE ≈ c/ρ̂` (pendiente ≈ −1), descomposición de los dos modos, regla diagnóstica
accionable (AUC 0.94, validada held-out), generalización (estimador estimado `Â`, otro estimador,
familias de DGP), inferencia/`bounds` con cobertura probada (Apéndice A) y aplicación al dataset real
NSW. Apéndices de teoría, protocolo Monte Carlo y reproducibilidad. 90 tests `pytest`.

### Reproducir el paper

```bash
pip install -e .            # deps: numpy scipy cvxpy pandas matplotlib pytest
./run_small.sh              # ~5 min: tests + pipeline con R reducido (verifica que corre)
./run_full.sh              # lento: R titulares (los números de docs/paper_ejs.tex)
./reproduce_paper.sh       # regenera figuras F1–F8 + CSV y COMPILA docs/paper_ejs.pdf
```

Salidas esperadas: figuras en `docs/figuras/` (F1 colapso, F2/F3 no-colapso/fase, F4 regla,
F5 NSW, F6 bounds, F7 inferencia, F8 residuos), CSV de cada experimento en `results/`, y los CSV
usados para los números titulares congelados en `results/frozen/` (p.ej. `robustez_rho.csv`, la
comparación ρ0 vs ρ̂ y el colapso con `A` aleatoria/sobreidentificada). El PDF de envío queda en
`docs/paper_ejs.pdf` (y el preview en `article` en `docs/paper_en.pdf`).

### Infraestructura (M0, validada)

Incluye: DGP binario con `θ0` conocido (orden fijo `θ=(π11,π10,π01,π00)`), proxy `C ~ P(C|T)`,
tratamiento aleatorizado, momentos incondicionales `P̂(X,Y,C)`, matriz `A` oráculo con
diagnósticos de rango/espectro/condición, estimadores plug-in / CLS (cvxpy) / Lagrangiano
aumentado (scipy), funcionales PNS/PN/PS como objetos, bootstrap básico, harness Monte Carlo,
escalar `ρ̂` preliminar, tests y CSV reproducibles.

**Estimador titular implementado**: la replicación de Shingaki–Kuroki (2021), Caso 2
(`estimadores/paper/shingaki2021.py`) + su DGP de validación (`dgp/shingaki2021.py`, Tablas 1 y
C.1 del paper). Las matrices del método (`Mx1=diag(1,1,0,0)`, `Mx0=diag(1,0,1,0)`, `S`) están
**confirmadas contra el material suplementario** (ec. A.23–A.26, B.15–B.28). `S` se recupera por
diagonalización conjunta de `Bx=P̂x⁻¹Q̂x` (autovectores izquierdos comunes, exactos a nivel
poblacional), con la validez de `α` por proyección al simplex. Validado contra las Tablas 2 y C.2
del paper: medias de `p(u2)=PNS` convergen a 0.25 y 0.3125 respectivamente, `p(u2)−p(u3)≈0`, y
exacto a nivel poblacional. *Caveat*: el caso de estudio real NSW (Tabla D.1, con Condición 6
casi violada) no se reproduce punto a punto — ahí el óptimo finito-muestral del paper depende de
la dinámica exacta de su Algoritmo 2 (init/paso/ρ no especificados en el paper).

No incluye todavía: estimación real de `η`/`Â` para el modelo de un solo proxy, outcome
multivaluado, tratamiento continuo, inferencia robusta en frontera, overlap/propensity funcional.

## Instalación

```bash
pip install -e .
```

(`cvxpy` es el solver de referencia para CLS; si falta, CLS cae a un backend scipy SLSQP.)

## Uso rápido

```bash
pytest -q                      # suite de validación (90 tests)
./run_small.sh                 # pipeline reducido de un comando (~5 min)
# o individualmente:
python -m estimadores_po.experimentos.experimento_proxy --R 200 --sin-bootstrap        # C1: colapso ρ̂
python -m estimadores_po.experimentos.diagnostico_c2 --R 150                            # C2: regla accionable
python -m estimadores_po.experimentos.inferencia_c3 --R 120 --B 49                      # C3: bootstrap/subsampling/bayes
python -m estimadores_po.experimentos.experimento_multivaluado --R 150                  # ρ̂ con L=K²
python -m estimadores_po.experimentos.experimento_bounds --R 120                        # bounds + IM
python -m estimadores_po.experimentos.experimento_ablation --R 50                       # E5–E11 + tuning data-driven
python -m estimadores_po.experimentos.experimento_nc_rho --R 12                         # ρ̂ en non-compliance (lento)
```

## Generalización: ρ̂ con más tipos latentes

El mismo escalar `ρ̂ = σ_min(A)·√N_min` colapsa el fase-diagrama al crecer la dimensión latente
`L = K²` (problema abstracto `m=Aθ`, A oráculo + CLS; `experimentos/experimento_multivaluado.py`):
barriendo `K∈{2,3,4}`, `n` y `δ`, la TV(θ̂,θ0) colapsa sobre ρ̂ con **R²=0.901 a través de K**,
frente a 0.63 (`n` solo) y 0.09 (`K` solo). Configuraciones de distinto `K` con igual ρ̂ tienen
TV similar: el escalar absorbe que `K` acopla sparsity e identificación.

## C2 (regla) y C3 (inferencia robusta)

- **C2 — regla accionable** (`experimentos/diagnostico_c2.py`): a nivel de instancia, ρ̂ predice
  si una estimación puntual es confiable con **AUC=0.884** (vs 0.65 de `n` solo). La regla
  *confiar si ρ̂ ≥ 0.253* tiene accuracy **0.808 in-sample y 0.808 held-out por configuración**
  (generaliza sin overfit). `diagnosticar(X,Y,Z,W,c)` devuelve el veredicto al practicante.
- **C3 — inferencia robusta** (`experimentos/inferencia_c3.py`): bootstrap vs subsampling vs
  bayesiano (Dirichlet sobre las 64 celdas). En la zona de proxy débil **ningún IC rescata** —
  bootstrap y bayes dan cobertura 1.00 con longitud ≈ todo `[0,1]` (no-identificación
  estructural), y el subsampling colapsa (cobertura 0.13). Esto valida la decisión de C2: ahí hay
  que retroceder a *bounds*, no a un IC puntual. El bayesiano es el robusto recomendado (calibrado
  en la frontera, honestamente ancho cuando no hay identificación).
- **Bounds (§9) e Imbens–Manski** (`diagnostico/bounds.py`): el fallback concreto de C2. El
  intervalo identificado `[ψ_lo,ψ_hi]` (LP `min/max c·θ s.a. ‖Aθ−m̂‖∞≤ε`) **cubre la verdad en
  toda configuración** (cobertura 1.000) y su ancho rastrea ρ̂; el IC de Imbens–Manski es 3–5×
  más angosto con cobertura ~0.91. Pipeline: ρ̂ alto → estimación puntual; ρ̂ bajo → bounds / IM.

## Resultado central (C1): el escalar ρ̂ colapsa el fase-diagrama

Con el estimador titular sobre el DGP del paper, barriendo tamaño muestral `n` (sparsity) y
fuerza del proxy `δ` (identificación), el escalar **`ρ̂ = σ_min(P̂x)·√n_x`** (motivado por el
delta-method del paper) predice el RMSE(PNS) a través de configuraciones: R² log-log = **0.895**,
frente a 0.75 (`δ` solo), 0.74 (`κ` solo) y **0.13 (`n` solo)**. Al ordenar por `ρ̂`, `n` y `δ`
quedan intercalados — el escalar combina ambos modos de falla. La zona de proxy débil (`δ=0.3`)
no se arregla con datos (RMSE≈0.34 a cualquier `n`, `κ(P̂x)` crece con `n`). En esa zona el
bootstrap "cubre" al 100 % pero con **IC de longitud ≈1.0** (todo `[0,1]`, inferencia vacua:
patología de instrumento débil); con proxy fuerte el IC es informativo (longitud→0 con `n`).

## Estructura

```
src/estimadores_po/
  core/        simplex, matriz de mezcla A (oráculo) + diagnósticos, funcionales
  dgp/         generación de datos simulados (θ0, proxy, tratamiento, Y)
  momentos/    (X,Y,C) → m̂ incondicional
  estimadores/ plugin, CLS, AugLag, paper/ (Shingaki–Kuroki, Kawakami)
  inferencia/  bootstrap
  metricas/    bias/RMSE funcionales, TV, frontera, residuos, convergencia, MC-SE
  diagnostico/ escalar ρ̂ y bounds del conjunto identificado
  experimentos/ config, harness Monte Carlo, runner CLI, estudios del paper
```

## Cita

Si usás este código, citá el repositorio (ver `CITATION.cff`, DOI
[10.5281/zenodo.20692879](https://doi.org/10.5281/zenodo.20692879)) y el artículo:

> M. Rodríguez Castro, *A finite-sample diagnostic for sparsity and weak identification in latent
> moment estimation* (manuscrito enviado, 2026).

## Licencia

Código bajo licencia [MIT](LICENSE). El texto y las figuras del manuscrito (`docs/`) son © del autor.
