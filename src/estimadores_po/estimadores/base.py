"""Interfaz común de los estimadores.

CONTRATO: fit(m̂, A, W=None, **opts) -> ResultadoEstimacion. El estimador recibe SOLO
el vector de momentos m̂, la matriz de mezcla A y, opcionalmente, pesos W. NUNCA recibe el
tipo latente T ni θ0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ResultadoEstimacion:
    theta: np.ndarray
    exito: bool = True
    n_iter: int = 0
    residuo_final: float = float("nan")     # ‖Aθ - m‖_2
    objetivo_final: float = float("nan")     # ½‖Aθ - m‖²_W
    solver: str = ""
    extra: dict = field(default_factory=dict)


class Estimador:
    """Base. `nombre` debe incluir versión para trazabilidad en los CSV."""

    nombre: str = "base"

    def fit(
        self,
        m_hat: np.ndarray,
        A: np.ndarray,
        W: np.ndarray | None = None,
        **opts,
    ) -> ResultadoEstimacion:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.nombre!r})"


def residuo(A: np.ndarray, theta: np.ndarray, m: np.ndarray) -> float:
    return float(np.linalg.norm(A @ theta - m))


def objetivo_wls(A: np.ndarray, theta: np.ndarray, m: np.ndarray, W: np.ndarray | None) -> float:
    r = A @ theta - m
    if W is None:
        return 0.5 * float(r @ r)
    Wv = np.asarray(W, dtype=float)
    if Wv.ndim == 1:
        return 0.5 * float(r @ (Wv * r))
    return 0.5 * float(r @ Wv @ r)
