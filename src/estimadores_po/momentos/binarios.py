"""Momentos observables del caso binario: (X, Y, C) -> m̂.

M0 usa momentos INCONDICIONALES:  m̂_{x,y,c} = P̂(X=x, Y=y, C=c) = N_{x,y,c} / n.
Sin condicionar ni normalizar por C o por X (eso podría incorporarse luego si el paper
lo requiere). El orden de m̂ coincide con core.tipos.filas_observables(J), de modo que
m̂ y la matriz de mezcla A comparten el orden de filas: m ≈ A·θ.
"""

from __future__ import annotations

import numpy as np

from ..core.tipos import n_filas_observables


def _indice_fila(X: np.ndarray, Y: np.ndarray, C: np.ndarray, J: int) -> np.ndarray:
    """Índice plano de (x,y,c) en el orden canónico (x outer, y, c inner)."""
    return X * (2 * J) + Y * J + C


def momentos_incondicionales(X, Y, C, J: int) -> np.ndarray:
    """Vector m̂ de longitud 4J con las frecuencias P̂(X=x, Y=y, C=c)."""
    X = np.asarray(X).astype(int)
    Y = np.asarray(Y).astype(int)
    C = np.asarray(C).astype(int)
    n = X.size
    if n == 0:
        raise ValueError("muestra vacía")
    q = n_filas_observables(J)
    r = _indice_fila(X, Y, C, J)
    conteos = np.bincount(r, minlength=q)
    return conteos.astype(float) / n


def conteos_celda(X, Y, C, J: int) -> np.ndarray:
    """Conteos enteros N_{x,y,c} (longitud 4J), mismo orden que m̂."""
    X = np.asarray(X).astype(int)
    Y = np.asarray(Y).astype(int)
    C = np.asarray(C).astype(int)
    q = n_filas_observables(J)
    return np.bincount(_indice_fila(X, Y, C, J), minlength=q).astype(int)
