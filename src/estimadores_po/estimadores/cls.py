"""Estrategia 2: mínimos cuadrados restringidos (CLS) sobre el simplex.

    min_θ  ½‖Aθ - m̂‖²_W   s.a.  θ ≥ 0,  1ᵀθ = 1.

cvxpy es el solver de REFERENCIA (confiable, convexo). Para los lazos internos del
bootstrap se ofrece un backend scipy SLSQP más rápido; un test verifica que ambos coinciden
en un caso fácil. Si CLS (cvxpy) y AugLag discrepan en un caso fácil, se revisa AugLag.
"""

from __future__ import annotations

import numpy as np

from .base import Estimador, ResultadoEstimacion, objetivo_wls, residuo

try:  # cvxpy es la referencia; si falta, se cae a SLSQP.
    import cvxpy as cp

    _TIENE_CVXPY = True
except Exception:  # pragma: no cover
    _TIENE_CVXPY = False


def _sqrt_w(W, q):
    if W is None:
        return np.ones(q)
    Wv = np.asarray(W, dtype=float)
    return np.sqrt(Wv if Wv.ndim == 1 else np.diag(Wv))


def _resolver_cvxpy(A, m, W):
    q, L = A.shape
    sw = _sqrt_w(W, q)
    theta = cp.Variable(L, nonneg=True)
    obj = cp.Minimize(0.5 * cp.sum_squares(cp.multiply(sw, A @ theta - m)))
    prob = cp.Problem(obj, [cp.sum(theta) == 1])
    prob.solve()
    exito = prob.status in ("optimal", "optimal_inaccurate") and theta.value is not None
    th = np.asarray(theta.value, dtype=float) if exito else np.full(L, 1.0 / L)
    return th, exito, prob.solver_stats.num_iters if prob.solver_stats else 0


def _resolver_slsqp(A, m, W):
    from scipy.optimize import minimize

    q, L = A.shape
    Wv = None if W is None else np.asarray(W, dtype=float)

    def f(th):
        return objetivo_wls(A, th, m, Wv)

    def jac(th):
        r = A @ th - m
        if Wv is None:
            return A.T @ r
        return A.T @ (Wv * r) if Wv.ndim == 1 else A.T @ (Wv @ r)

    x0 = np.full(L, 1.0 / L)
    cons = [{"type": "eq", "fun": lambda th: th.sum() - 1.0, "jac": lambda th: np.ones(L)}]
    res = minimize(
        f, x0, jac=jac, bounds=[(0.0, 1.0)] * L, constraints=cons,
        method="SLSQP", options={"maxiter": 200, "ftol": 1e-12},
    )
    th = np.clip(res.x, 0.0, None)
    s = th.sum()
    if s > 0:
        th = th / s
    return th, bool(res.success), int(res.nit)


class EstimadorCLS(Estimador):
    def __init__(self, backend: str = "cvxpy"):
        if backend == "cvxpy" and not _TIENE_CVXPY:
            backend = "slsqp"
        self.backend = backend
        self.nombre = f"cls-{backend}-v0"

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, dtype=float)
        m = np.asarray(m_hat, dtype=float)
        backend = opts.get("backend", self.backend)
        if backend == "cvxpy" and _TIENE_CVXPY:
            theta, exito, nit = _resolver_cvxpy(A, m, W)
            solver = "cvxpy"
        else:
            theta, exito, nit = _resolver_slsqp(A, m, W)
            solver = "slsqp"
        return ResultadoEstimacion(
            theta=theta,
            exito=exito,
            n_iter=nit,
            residuo_final=residuo(A, theta, m),
            objetivo_final=objetivo_wls(A, theta, m, W),
            solver=solver,
        )
