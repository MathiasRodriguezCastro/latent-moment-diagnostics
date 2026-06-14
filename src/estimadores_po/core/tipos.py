"""Orden canónico del vector latente y de las celdas observables (caso binario).

INVARIANTE FIJO (no cambiar sin actualizar todos los tests):

    θ = (π_11, π_10, π_01, π_00),

donde el tipo latente es t = (y1, y0) = (Y(1), Y(0)) y π_{y1 y0} = P{Y(1)=y1, Y(0)=y0}.

El orden de los tipos es, por índice:
    0 -> (1, 1)   outcome ocurre con o sin tratamiento
    1 -> (1, 0)   tratamiento CAUSA el outcome   (PNS = π_10)
    2 -> (0, 1)   tratamiento PREVIENE el outcome
    3 -> (0, 0)   outcome no ocurre en ningún caso

Las celdas observables (x, y, c) se ordenan iterando x ∈ {0,1}, luego y ∈ {0,1},
luego c ∈ {0,...,J-1}. Tanto la matriz de mezcla A como el vector de momentos m̂
usan ESTE mismo orden de filas.
"""

from __future__ import annotations

# Orden canónico de tipos latentes: índice -> (y1, y0).
TIPOS_BINARIOS: tuple[tuple[int, int], ...] = ((1, 1), (1, 0), (0, 1), (0, 0))
L_BINARIO: int = len(TIPOS_BINARIOS)  # = 4

# Índice de cada tipo dentro de θ.
INDICE_TIPO: dict[tuple[int, int], int] = {t: i for i, t in enumerate(TIPOS_BINARIOS)}

# Índices nombrados (legibilidad en estimandos).
IDX_PI11 = INDICE_TIPO[(1, 1)]  # 0
IDX_PI10 = INDICE_TIPO[(1, 0)]  # 1
IDX_PI01 = INDICE_TIPO[(0, 1)]  # 2
IDX_PI00 = INDICE_TIPO[(0, 0)]  # 3


def indice_tipo(y1: int, y0: int) -> int:
    """Índice en θ del tipo (y1, y0)."""
    return INDICE_TIPO[(y1, y0)]


def etiqueta_tipo(i: int) -> str:
    """Etiqueta 'pi_{y1 y0}' del tipo en la posición i."""
    y1, y0 = TIPOS_BINARIOS[i]
    return f"pi_{y1}{y0}"


def filas_observables(J: int) -> list[tuple[int, int, int]]:
    """Orden canónico de celdas observables (x, y, c).

    x ∈ {0,1}, y ∈ {0,1}, c ∈ {0,...,J-1}. Longitud = 4*J.
    """
    if J < 1:
        raise ValueError(f"J debe ser >= 1, se recibió {J}")
    return [(x, y, c) for x in (0, 1) for y in (0, 1) for c in range(J)]


def n_filas_observables(J: int) -> int:
    return 4 * J
