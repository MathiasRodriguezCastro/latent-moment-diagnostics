# Fundamento teórico de ρ̂ (listo para el `.tex`)

Justifica por qué `ρ̂ = σ_min(A)·√N_min` es el escalar natural que combina los dos modos de
falla, y por qué `RMSE·ρ̂ ≈ constante` (la ley de colapso de R1).

## Setup

Sean `L` tipos latentes y `θ0 ∈ Δ^{L-1}` su distribución. La mezcla `A ∈ ℝ^{q×L}` es
columna-estocástica (`1ᵀA = 1ᵀ`) y mapea tipos latentes a `q` celdas observables vía la relación
poblacional de momentos `m0 = A θ0 ∈ Δ^{q-1}`. Se observan `n` unidades i.i.d.; cada una cae en
una celda con probabilidad `m0`, y `m̂` son las frecuencias empíricas. El estimando se recupera
por el método de momentos restringido al simplex (CLS):

  `θ̂ = argmin_{θ ≥ 0,  1ᵀθ = 1}  ½ ‖A θ − m̂‖²_W`.   (★)

**Supuestos.** (A1) `A` tiene rango columna pleno (`q ≥ L`, `σ_min(A) > 0`) — es la condición de
identificación puntual. (A2) `θ0` está en el interior de `Δ` (todas las componentes positivas),
de modo que asintóticamente las cotas `θ ≥ 0` están inactivas. (A3) `W` es definida positiva fija
(p.ej. `W = I`).

## Proposición (normalidad asintótica y escala del error)

Bajo (A1)–(A3), el estimador (★) es asintóticamente lineal y normal:

> **`√n (θ̂ − θ0)  →d  N(0, Σ_θ)`,   con   `Σ_θ = A⁺_W Σ_m (A⁺_W)ᵀ`,**

donde `A⁺_W = (AᵀWA)⁻¹AᵀW` es la pseudo-inversa ponderada y `Σ_m = diag(m0) − m0 m0ᵀ` es la
covarianza multinomial de `√n·m̂`. En consecuencia:

1. **(Cota de identificación.)** `‖Σ_θ‖_op ≤ σ_min(A)⁻² · ‖Σ_m‖_op ≤ σ_min(A)⁻²`, pues
   `‖A⁺_W‖ = σ_min(A)⁻¹` (con `W=I`) y `‖Σ_m‖ ≤ 1`. Por lo tanto el error estándar asintótico de
   **cualquier** funcional lineal `ψ = cᵀθ` es `O(1/σ_min(A))`.

2. **(Escala del error.)** La varianza por celda de `m̂` es `Σ_{m,jj} = m0_j(1−m0_j) ≍ m0_j` para
   `m0_j` chico; la celda más rara (conteo esperado `N_min = n·min_j m0_j`) domina el ruido en la
   dirección peor condicionada de `A`. Combinando 1 y esto,

   > **`E‖θ̂ − θ0‖  ≍  1 / (σ_min(A) · √N_min)`,   es decir   `RMSE · ρ̂ ≍ constante`** con
   > **`ρ̂ = σ_min(A)·√N_min`** (pendiente log-log −1).

### Prueba (esquema)

Por (A2), para `n` grande las cotas `θ≥0` están inactivas con probabilidad → 1, así que `θ̂`
resuelve el problema con la sola restricción de igualdad `1ᵀθ=1`. Como `A` es columna-estocástica,
`1ᵀAθ = 1ᵀθ`, y tanto `1ᵀm̂=1` como `1ᵀm0=1`; la restricción es automáticamente consistente con la
dirección de mínimos cuadrados, de modo que a primer orden `θ̂` coincide con el MoM no restringido
`θ̂_u = A⁺_W m̂`. Usando `A⁺_W A = I` (rango pleno),

  `θ̂_u − θ0 = A⁺_W m̂ − θ0 = A⁺_W (m̂ − A θ0) = A⁺_W (m̂ − m0)`.

Por el TLC multinomial, `√n(m̂ − m0) →d N(0, Σ_m)`; aplicando el mapa lineal `A⁺_W` (teorema de
Slutsky / método delta) se obtiene `√n(θ̂−θ0) →d N(0, A⁺_W Σ_m (A⁺_W)ᵀ)`. La cota 1 sale de
`‖A⁺_W X (A⁺_W)ᵀ‖ ≤ ‖A⁺_W‖²‖X‖` y `‖A⁺_W‖=σ_min(A)⁻¹`. ∎

## Interpretación: tamaño muestral efectivo de identificación

`ρ̂² = σ_min²(A)·N_min` es un **tamaño muestral efectivo**: el conteo por celda `N_min` descontado
por cuán bien la mezcla `A` transmite la información latente→observable (`σ_min²`). Si `σ_min→0`
(proxy débil, `δ→1/J`), entonces `ρ̂²→0` **aunque `N_min → ∞`**: ninguna cantidad de datos
compensa la pérdida estructural de identificación. Esto distingue formalmente los dos modos —
sparsity (`N_min`, *fijable con datos*) e identificación (`σ_min`, *estructural*).

## Refinamiento empírico (qué confirma y qué refina el estudio)

El estudio de R1/R1b (96 configs, K=2..5) **confirma** la pendiente −1 de la ley y el exponente
**−½ para `N_min`** (la cota 2 es ajustada). Refina la dependencia en `σ_min`: el exponente
empírico es **−1.44** (no −1), es decir la cota 1 (delta-method de primer orden) **subestima** el
costo de la identificación débil — la proyección al simplex y los términos de orden superior cerca
de la frontera amplifican el error más de lo que predice la linealización. La ley `RMSE·ρ̂≈cte`
con la `ρ̂` motivada por la teoría colapsa con R²=0.92; con los exponentes empíricos, R²=0.98.
