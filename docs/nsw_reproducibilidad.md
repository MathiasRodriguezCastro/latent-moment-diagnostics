# Reproducibilidad del caso de estudio NSW (Shingaki & Kuroki 2021, Tabla D.1)

**Conclusión:** el resultado exacto del paper para el dataset real NSW —
`û = (p̂(u1),p̂(u2),p̂(u3),p̂(u4)) = (0.289, 0.297, 0.236, 0.177)`— **no es reproducible de
forma determinística** a partir de la información publicada (paper + suplemento). No es una
falla de implementación: es una **subdeterminación del método** en datos reales mal
condicionados.

## Lo que SÍ está verificado

- Las matrices `P̂x1, P̂x0, Q̂x1, Q̂x0` del caso NSW (dadas en la Tabla D.1) están correctamente
  cargadas, y el estimando (`û = p̂(x1)(P̂x1Ŝ⁻¹)ᵀe1 + p̂(x0)(P̂x0Ŝ⁻¹)ᵀe1`) es el correcto.
- La respuesta del paper **ES alcanzable**: con búsqueda multi-start + las 24 permutaciones de
  fila se encuentra una `Ŝ` cuyo `û` queda a residual ≈ 0.005 del objetivo, con `p̂(x1) ≈ 0.41`
  (consistente con la fracción tratada real del NSW, ~185/445 ≈ 0.42). Es decir, la matemática
  y las matrices son correctas.

## Por qué no se reproduce determinísticamente

1. **La respuesta correcta es un óptimo LOCAL, no global.** El objetivo del paper (B.21,
   `min_S Σ_x ‖S B̂x − Mx S‖²`) tiene, en estos datos, un mínimo global DEGENERADO (residual
   ≈ 0.95, con `û` que colapsa una componente a 0) distinto de la respuesta del paper (residual
   ≈ 5.15). Minimizar el residual lleva a la solución equivocada.

2. **La permutación correcta NO es la de menor pérdida.** El paso de búsqueda de permutación
   del Algoritmo 2 (línea 26) elige la permutación de filas de menor pérdida; en NSW esa
   permutación da la solución degenerada, no la del paper.

3. **Ninguna regla de selección target-blind la recupera.** Se probaron: menor pérdida, mejor
   condición de `S`, y `û` más interior (max minₖ ûₖ). Ninguna selecciona la respuesta del paper
   sin conocerla de antemano.

4. **El init y los hiperparámetros del Algoritmo 2 no están especificados.** El suplemento dice
   solo "Θ⁽⁰⁾ es el punto inicial"; el paso `α`, las iteraciones `T` y `ρ` no se dan. La
   respuesta del paper depende de la trayectoria exacta del descenso de gradiente desde SU init,
   que no es público. El propio paper señala que en NSW la **Condición 6 casi no se cumple**
   (matrices con determinante chico) y que sólo usó 991/1000 réplicas bootstrap con matrices
   invertibles — es decir, reconoce la inestabilidad de este caso.

## Implicación

Esto es coherente con la tesis del proyecto: NSW cae en la **zona de identificación débil**,
donde el estimador puntual es inestable y depende de detalles del algoritmo. Es exactamente el
régimen en el que la regla C2 diría "no confiable" y habría que reportar **bounds** en vez de un
punto. La irreproducibilidad puntual del NSW es, en sí misma, evidencia del fenómeno que el
proyecto mide.

**En cambio, las simulaciones bien condicionadas (Tablas 2 y C.2) sí se reproducen** con el
estimador de producción (diagonalización conjunta), porque ahí la respuesta correcta es el
mínimo global y la identificación es fuerte.
