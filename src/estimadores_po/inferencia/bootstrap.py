"""Estrategia 10a: bootstrap no-paramétrico (con sus límites explícitos).

En M0 se VERIFICA QUE CORRE y reporta diagnósticos honestos, no que "demuestra" cobertura
perfecta. Se documenta que en la frontera del simplex el bootstrap ingenuo es INCONSISTENTE
(Andrews, 2000): las alternativas consistentes (subsampling, bayesiano, Imbens–Manski) son
trabajo de M3, no de M0.

A es la matriz oráculo (fija); cada remuestreo recomputa m̂ y re-ajusta el estimador.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..momentos.binarios import momentos_incondicionales


@dataclass
class ResultadoBootstrap:
    ci: tuple[float, float]
    psi_estrellas: np.ndarray
    n_fallos: int
    tasa_fallos: float
    finito: bool
    B: int


def _indices_remuestreo(X, rng, estratificado):
    n = X.size
    if not estratificado:
        return rng.integers(0, n, size=n)
    idx = np.empty(n, dtype=int)
    pos = 0
    for x in (0, 1):
        sel = np.nonzero(X == x)[0]
        if sel.size == 0:
            continue
        idx[pos:pos + sel.size] = rng.choice(sel, size=sel.size, replace=True)
        pos += sel.size
    return idx[:pos] if pos < n else idx


def bootstrap_thetas(
    muestra,
    estimador,
    A,
    B: int,
    rng: np.random.Generator,
    estratificado: bool = False,
    backend: str = "slsqp",
):
    """B re-ajustes bootstrap; devuelve (thetas (B',L), n_fallos).

    Hace UN solo pase de remuestreo y deja que el llamador derive intervalos para varios
    funcionales del mismo conjunto de θ*, en vez de remuestrear por funcional.
    """
    X, Y, C, J = muestra.X, muestra.Y, muestra.C, muestra.J
    thetas = []
    n_fallos = 0
    for _ in range(B):
        idx = _indices_remuestreo(X, rng, estratificado)
        m_b = momentos_incondicionales(X[idx], Y[idx], C[idx], J)
        res = estimador.fit(m_b, A, backend=backend)
        if res.exito and np.all(np.isfinite(res.theta)):
            thetas.append(res.theta)
        else:
            n_fallos += 1
    thetas = np.asarray(thetas, dtype=float) if thetas else np.empty((0, A.shape[1]))
    return thetas, n_fallos


def ci_percentil(valores, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo percentil [q_{α/2}, q_{1-α/2}] de un vector de réplicas bootstrap."""
    valores = np.asarray(valores, dtype=float)
    if valores.size < 2:
        return (float("nan"), float("nan"))
    return (
        float(np.quantile(valores, alpha / 2)),
        float(np.quantile(valores, 1 - alpha / 2)),
    )


def bootstrap_funcional(
    muestra,
    estimador,
    A,
    funcional,
    B: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
    estratificado: bool = False,
    backend: str = "slsqp",
) -> ResultadoBootstrap:
    """Intervalo percentil bootstrap para ψ = funcional(θ). `backend` rápido para el lazo."""
    X, Y, C, J = muestra.X, muestra.Y, muestra.C, muestra.J
    psis = []
    n_fallos = 0
    for _ in range(B):
        idx = _indices_remuestreo(X, rng, estratificado)
        m_b = momentos_incondicionales(X[idx], Y[idx], C[idx], J)
        res = estimador.fit(m_b, A, backend=backend)
        if res.exito and np.all(np.isfinite(res.theta)):
            psis.append(funcional.value(res.theta))
        else:
            n_fallos += 1
    psis = np.asarray(psis, dtype=float)
    if psis.size >= 2:
        lo = float(np.quantile(psis, alpha / 2))
        hi = float(np.quantile(psis, 1 - alpha / 2))
    else:
        lo = hi = float("nan")
    return ResultadoBootstrap(
        ci=(lo, hi),
        psi_estrellas=psis,
        n_fallos=n_fallos,
        tasa_fallos=n_fallos / B if B else float("nan"),
        finito=bool(np.isfinite(lo) and np.isfinite(hi)),
        B=B,
    )
