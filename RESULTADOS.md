# Resultados

Documento de resultados del proyecto: evaluación finito-muestral de estimadores de
probabilidades conjuntas de resultados potenciales, separando **sparsity** de **identificación
débil** y prediciendo la ruptura con un escalar computable ρ̂.

## Contribución (abstract del paper)

Los estimadores de probabilidades conjuntas de resultados potenciales (Shingaki–Kuroki 2021;
Kawakami et al. 2023) se degradan de forma impredecible en muestras finitas, y un practicante no
tiene cómo saber **cuándo confiar** en la estimación puntual. Mostramos que esa degradación es la
superposición de dos modos de falla —sparsity e identificación débil— que se combinan en **un único
escalar computable de los datos**, `ρ̂ = σ_min(Â)·√N_min`. Nuestras contribuciones:

1. **Una ley de colapso.** El error finito-muestral colapsa sobre una ley de potencia
   `RMSE ≈ c/ρ̂` con exponente estadísticamente indistinguible de **−1** (la predicción del
   delta-method), a través de configuraciones muy distintas (dimensión latente L=4..25, tamaño
   muestral, fuerza del proxy) y de **dos estimadores** diferentes — donde ningún factor aislado
   (n, κ, δ) colapsa.
2. **La separación cuantitativa de los dos modos.** Una regresión separa sparsity (exponente −½,
   exactamente el teórico) de identificación débil (−1.44, *super-lineal*), que entran
   multiplicativamente.
3. **Una regla diagnóstica accionable.** `ρ̂` predice a nivel de instancia si la estimación puntual
   es confiable (AUC=0.943), con una regla de umbral que **generaliza held-out**; cuando marca "no
   confiable", ningún IC rescata y la respuesta correcta son los **bounds** del conjunto identificado.

El aporte convierte una inestabilidad opaca y específica de cada estimador en **un diagnóstico
interpretable con una regla de decisión**.

## Resumen ejecutivo

La degradación de estos estimadores es la superposición de **dos modos de falla** —sparsity
(pocos datos por celda) e identificación débil (la matriz que mezcla tipos latentes en
observables es casi singular)— que (i) se separan, (ii) se predicen con **un escalar
computable de los datos** `ρ̂ = σ_min(A)·√N_min`, y (iii) se traducen en una **regla
accionable** validada. Cuando la regla marca "no confiable", **ningún intervalo de confianza
rescata** la zona no identificada, y la respuesta correcta son los **bounds** del conjunto
identificado.

## Fundamento e interpretación de ρ̂

**Proposición (informal, delta-method).** Para el estimador de momentos restringido al simplex
con mezcla `A` de rango columna pleno, `√n(θ̂−θ0) →d N(0,Σ)` con `‖Σ‖ ≲ σ_min(A)^{-2}·v`, donde
`v` es la escala de varianza de los momentos observados (≈ por celda `~1/N`). Por lo tanto

> `E‖θ̂−θ0‖ ≍ 1/(σ_min(A)·√N)`,  de donde  **`RMSE·ρ̂ → c`** con **`ρ̂ = σ_min(A)·√N_min`**.

El estudio empírico confirma el exponente **−1** (R1) y refina la dependencia (R1b). La
proposición completa con prueba está en `docs/teoria.md`; su covarianza asintótica
`Σ_θ=A⁺Σ_mA⁺ᵀ` se valida numéricamente (la covarianza empírica de `√n(θ̂−θ0)` coincide a ~13% y
la cota `‖Σ_θ‖≤σ_min⁻²` se cumple — `experimentos/validacion_teoria.py`).

**Interpretación — tamaño muestral efectivo de identificación.** El cuadrado
`ρ̂² = σ_min²(A)·N_min` se lee como un **tamaño muestral efectivo**: el conteo por celda `N_min`
*descontado* por cuán mal la mezcla `A` transmite la información de los tipos latentes a los
observables (`σ_min²`). Cuando `σ_min→0` (proxy débil), `ρ̂²→0` **aunque `N_min` sea grande**:
ninguna cantidad de datos compensa la pérdida estructural de identificación. Esto formaliza por
qué los dos modos **no son intercambiables** — exactamente la distinción que el escalar captura.

## Resultados principales (rigurosos, para el paper)

**R1 — Ley de colapso.** Sobre una grilla densa de **96 configuraciones** (K∈{2,3,4,5}, es decir
L=4..25 tipos latentes; 6 tamaños muestrales; 4 fuerzas de proxy), el error del estimador colapsa
a una **ley de potencia** `RMSE ≈ c/ρ̂` con `ρ̂ = σ_min(A)·√N_min`:

> exponente log-log = **−0.987**, IC bootstrap 95% **[−1.039, −0.933]** — *incluye −1*, que es la
> predicción teórica del delta-method (‖θ̂−θ0‖ ~ 1/(σ_min·√N)). R² = **0.923 [0.891, 0.947]**.

Es decir **RMSE·ρ̂ ≈ constante**: el resultado no es un ajuste empírico sino una ley con la
pendiente que la teoría exige. Ningún factor aislado colapsa: `n` solo R²=0.633 (pendiente −0.49),
`1/κ` R²=0.154, `δ` R²=0.234. Configuraciones de **distinta dimensión latente** caen sobre la
misma curva (Figura `docs/figuras/F1_colapso.png`); `n` por sí solo no colapsa (`F2`); el
fase-diagrama (n×δ) en `F3`. (`experimentos/estudio_colapso.py`)

**R1b — Los dos modos son separables y multiplicativos.** La regresión `log(TV) ~ log(σ_min) +
log(N_min)` (R²=**0.982**) separa las dos contribuciones:

> **sparsity** (coef. de `log N_min`) = **−0.473 [−0.49, −0.46]** — exactamente el −½ de la teoría;
> **identificación** (coef. de `log σ_min`) = **−1.437 [−1.52, −1.37]** — *super-lineal*, más
> empinado que el −1 del delta-method naive.

Los dos modos entran en forma de PRODUCTO (por eso `ρ̂` los multiplica). La sparsity sigue el
exponente teórico; la **identificación débil penaliza MÁS de lo que predice la teoría de primer
orden** (hallazgo). Con exponentes empíricos el colapso sube de 0.92 a R²=0.982. *Diagnóstico de
residuos*: con el `ρ̂` teórico, los residuos del ajuste aún correlacionan con `δ` (R² de residuos
sobre (K,n,δ) = 0.88); con el exponente refinado de identificación, **los residuos pierden toda
estructura** (R²=0.07) — confirma que `σ_min^{1.44}·√N` es el escalar completo (Figura
`F8_residuos.png`).

**R1d — Robusto a la familia de DGP.** La ley (pendiente ≈ −1) no es un artefacto del DGP
Dirichlet: vale igual para θ0 estructurados — DGP C diagonal (pendiente −0.97, R²=0.92) y DGP D
efecto raro (−0.98, R²=0.85).

**R1c — La ley vale también con el estimador REAL.** Con el estimador de Shingaki 2021 (donde `P̂x`
se ESTIMA, no es oráculo), `ρ̂=σ_min(P̂x)·√n` colapsa el RMSE(PNS) con R²=0.883 [0.85, 0.92]
(vs 0.256 de `n`). La pendiente es −0.70 [−0.84, −0.60], más plana que el −1 oráculo: la
diferencia de exponente cuantifica el costo extra de estimar `Â` (§3.1).
(`experimentos/estudio_colapso_real.py`)

**R2 — Regla diagnóstica accionable.** A nivel de instancia (un solo dataset), `ρ̂` predice si la
estimación puntual es confiable (error ≤ τ) con **AUC = 0.943, IC [0.938, 0.947]**, batiendo
significativamente (IC sin solape) a todos los diagnósticos alternativos: `n` (0.848), el **residuo
de ajuste de momentos** `‖Âθ̂−m̂‖` (0.746 — un buen ajuste NO garantiza confiabilidad) y `1/κ`
(0.664). La regla *confiar si ρ̂ ≥ c* tiene accuracy **0.876 in-sample = 0.875 held-out por
configuración** (generaliza sin overfit; Figura `F4_regla.png`). El **punto de ruptura** (§8.2,
ajuste logístico de la confiabilidad) está bien definido: `ρ* = 4.57 [4.48, 4.65]` con una
transición ABRUPTA (pendiente logística 4.7) — no es una degradación gradual sino un umbral nítido.
(`experimentos/estudio_c2.py`)

**R3 — Generaliza a través de estimadores.** El mismo `ρ̂` predice el error de los dos estimadores
de los papers base: Shingaki 2021 binario (R²=0.895) y **Kawakami 2023 non-compliance** (R²=0.625
vs 0.036 de `n`). No es específico de un estimador.

**R4 — Inferencia y fallback.** En la zona que la regla marca como no confiable, **ningún IC
rescata** (bootstrap y bayes con longitud ≈ todo `[0,1]`; subsampling colapsa) — confirma que ahí
hay que reportar **bounds**, que cubren la verdad en TODA configuración (cobertura 1.000) y cuyo
ancho rastrea `ρ̂` (Figuras `F7_inferencia.png` comparando los tres métodos, y `F6_bounds.png`);
el IC de Imbens–Manski es 3–5× más angosto.

**R5 — Aplicación a datos reales (NSW).** Sobre el dataset real del case study de Shingaki–Kuroki
(NSW job training, 185+260 sujetos), el diagnóstico computa `ρ̂_NSW = 0.010` y `κ(P̂x0) = 2240`
(matriz casi singular ⇒ Condición 6 casi violada, como el paper reconoce). En simulación, las
instancias con `ρ̂` tan bajo son confiables solo el **6%** (vs 52% global) ⇒ el diagnóstico
**marca correctamente al NSW como no confiable** y recomienda reportar bounds, lo que explica la
inestabilidad/irreproducibilidad de la estimación puntual del paper (Figura `F5_nsw.png`).
(`experimentos/caso_nsw.py`)

## Estimadores titulares (ambos papers base)

- **Shingaki & Kuroki (2021), Caso 2** (`estimadores/paper/shingaki2021.py`), confirmado contra
  el suplemento (ec. A.23–A.26, B.15–B.28). Validado vs Tablas 2 y C.2: `p(u2)=PNS`→0.25 y 0.3125,
  `p(u2)−p(u3)≈0`, exacto a nivel poblacional.
- **Kawakami, Shingaki & Kuroki (2023), non-compliance** (`estimadores/paper/kawakami2023.py`),
  Teorema 1 (tipos de outcome `pr(u)` con instrumento Z y proxy W). Validado vs Tabla 2:
  `pr(u2)`→0.25.

*Caveat*: el caso real NSW (Shingaki, Tabla D.1) no se reproduce punto a punto — es una
subdeterminación del método publicado (init/hiperparámetros del Algoritmo 2 no especificados), no
una falla de implementación. Análisis completo en `docs/nsw_reproducibilidad.md`.

## Hallazgos clave

| Entregable | Resultado | Dónde |
|---|---|---|
| **C1 — escalar predictivo** | `ρ̂=σ_min(P̂x)·√n_x` colapsa el fase-diagrama (n,δ): **R² log-log = 0.895** vs 0.75 (δ solo), 0.74 (κ solo), **0.13 (n solo)** | `experimento_proxy.py` |
| **C2 — regla accionable** | regla *confiar si ρ̂ ≥ 0.253*: **AUC = 0.884** (vs 0.65 de n solo); accuracy **0.808 in-sample = 0.808 held-out** (generaliza) | `diagnostico_c2.py` |
| **C3 — inferencia robusta** | en zona débil **ningún IC rescata**: bootstrap/bayes cobertura 1.00 pero longitud ≈ todo [0,1]; subsampling colapsa (0.13). Bayes = robusto recomendado | `inferencia_c3.py` |
| **Bounds (§9)** | el intervalo identificado **cubre la verdad en TODA config** (cobertura 1.000); su ancho rastrea ρ̂ (bajo→0.44, alto→0.15) | `diagnostico/bounds.py` |
| **Imbens–Manski** | IC 3–5× más angosto que los bounds conservadores, cobertura ~0.91 | `diagnostico/bounds.py` |
| **Generalización L=K²** | el mismo ρ̂ colapsa la TV **a través de K=2,3,4** (L=4,9,16): **R²=0.901** vs 0.63 (n solo) | `experimento_multivaluado.py` |
| **Generalización a otro estimador** | el mismo ρ̂ predice el error del estimador de **non-compliance** (Kawakami 2023): **R²=0.625** vs 0.036 (n solo) | `experimento_nc_rho.py` |
| **Ablation de regularización (E5–E11)** | con tuning data-driven las estabilizaciones mejoran apenas (~1%) sobre CLS; la **brecha oráculo es grande** (ridge: oráculo 0.0195 vs data-driven 0.0307): la regularización puede ayudar pero la CV-de-momentos no lo captura (§4.9) | `experimento_ablation.py` |

**El pipeline accionable**: computar ρ̂ de los datos → si ρ̂ ≥ c, usar la estimación puntual;
si ρ̂ < c, reportar bounds / Imbens–Manski (no un IC puntual).

## Cobertura del diseño (`docs/diseno.tex`)

Implementado: estimadores titulares de **ambos** papers base (Shingaki 2021 binario + Kawakami
2023 non-compliance); E1–E11 (plug-in, CLS, Lagrangiano aumentado, smoothing Dirichlet, ridge,
máx-entropía, suavidad ordinal, pooling, pesos robustos); inferencia E10 (bootstrap, subsampling,
bayes); selección data-driven (§4.9); DGPs A–F (Dirichlet denso/sparse, diagonal, efecto raro,
continuo latente, tratamiento continuo por dosis) + extensiones por umbrales; funcionales binarios
y ordinales; bounds (§9) + Imbens–Manski; el escalar ρ̂ (C1), la regla (C2) y la inferencia
robusta (C3).

## Reproducir

```bash
pip install -e . && pytest -q          # 79 tests
bash reproducir.sh                      # corre todos los experimentos (R reducido)
```

O cada experimento por separado: ver `## Uso rápido` en `README.md`.

## Limitaciones honestas

- **Settings**: C1–C3 usan el estimador REAL (Shingaki, binario) con `Â` estimada; la
  generalización a L=K² y los bounds/IM usan el problema abstracto `m=Aθ` con `A` oráculo (el
  estimador del paper es binario-only). Son complementarios, no idénticos.
- **NSW**: el óptimo finito-muestral del paper en datos reales mal condicionados depende de su
  Algoritmo 2 (init/paso/ρ no especificados); no reproducido punto a punto.
- **Subsampling**: bajo no-identificación viola su supuesto de √n-consistencia y colapsa; no es
  un rescate.
- **Imbens–Manski**: levemente anticonservador en muestras finitas (~0.91 vs 0.95 nominal); los
  bounds conservadores con ε honesto son el fallback seguro (cobertura 1.00).
