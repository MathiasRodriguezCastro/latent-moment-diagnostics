"""Estrategia 1: método de momentos plug-in (baseline de control).

Resuelve A·θ = m̂ por mínimos cuadrados SIN restringir al simplex. Es rápido y simple,
pero PUEDE devolver θ fuera de rango (negativos, suma ≠ 1): justamente por eso sirve para
exhibir la métrica de violación del simplex. No es el rival titular.
"""

from __future__ import annotations

import numpy as np

from .base import Estimador, ResultadoEstimacion, objetivo_wls, residuo


class EstimadorPlugin(Estimador):
    nombre = "plugin-mom-v0"

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, dtype=float)
        m = np.asarray(m_hat, dtype=float)
        if W is None:
            theta, *_ = np.linalg.lstsq(A, m, rcond=None)
        else:
            Wv = np.asarray(W, dtype=float)
            sw = np.sqrt(Wv if Wv.ndim == 1 else np.diag(Wv))
            theta, *_ = np.linalg.lstsq(sw[:, None] * A, sw * m, rcond=None)
        return ResultadoEstimacion(
            theta=theta,
            exito=True,
            residuo_final=residuo(A, theta, m),
            objetivo_final=objetivo_wls(A, theta, m, W),
            solver="lstsq",
        )
