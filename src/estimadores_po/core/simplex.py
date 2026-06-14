"""Utilidades sobre el simplex de probabilidad Δ^{L-1}."""

from __future__ import annotations

import numpy as np


def es_simplex(theta: np.ndarray, tol: float = 1e-9) -> bool:
    """True si theta ≥ -tol componente a componente y suma ≈ 1."""
    theta = np.asarray(theta, dtype=float)
    return bool(np.all(theta >= -tol) and abs(theta.sum() - 1.0) <= tol)


def violacion_simplex(theta: np.ndarray) -> float:
    """Magnitud de violación del simplex: max(0, -min θ) + |Σθ - 1|.

    Cero si theta ∈ Δ. Útil como métrica (no como verificación booleana).
    """
    theta = np.asarray(theta, dtype=float)
    neg = max(0.0, float(-theta.min()))
    return neg + abs(float(theta.sum()) - 1.0)


def validar_simplex(theta: np.ndarray, tol: float = 1e-9) -> None:
    """Lanza ValueError si theta no está en el simplex dentro de tol."""
    if not es_simplex(theta, tol):
        raise ValueError(
            f"theta no está en el simplex (min={np.min(theta):.3e}, "
            f"suma={np.sum(theta):.6f}, viol={violacion_simplex(theta):.3e})"
        )


def proyectar_simplex(v: np.ndarray) -> np.ndarray:
    """Proyección euclídea de v sobre el simplex {θ ≥ 0, Σθ = 1}.

    Algoritmo de Duchi et al. (2008) / Wang & Carreira-Perpiñán (2013), O(L log L).
    """
    v = np.asarray(v, dtype=float).ravel()
    L = v.size
    if L == 0:
        raise ValueError("vector vacío")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, L + 1)
    cond = u - cssv / ind > 0
    rho = int(np.nonzero(cond)[0][-1]) + 1
    tau = cssv[rho - 1] / rho
    w = np.maximum(v - tau, 0.0)
    return w


def muestrear_dirichlet(rng: np.random.Generator, alpha: float, L: int) -> np.ndarray:
    """Muestra θ ~ Dirichlet(alpha · 1_L). alpha pequeño -> sparse; grande -> denso."""
    if alpha <= 0:
        raise ValueError(f"alpha debe ser > 0, se recibió {alpha}")
    return rng.dirichlet(np.full(L, float(alpha)))


def muestrear_categorica(rng: np.random.Generator, probs: np.ndarray, size: int) -> np.ndarray:
    """size muestras i.i.d. de Categorical(probs), devueltas como índices en {0,...,L-1}."""
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return rng.choice(probs.size, size=size, p=probs)
