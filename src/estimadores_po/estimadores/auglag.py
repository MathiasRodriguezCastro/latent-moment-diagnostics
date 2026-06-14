"""Estrategias 3/4: Lagrangiano aumentado con cotas (refleja la metodología de los papers).

    L_ρ(θ, λ) = Q(θ) + λ·h(θ) + (ρ/2)·h(θ)²,   Q(θ)=½‖Aθ-m̂‖²_W,  h(θ)=1ᵀθ - 1.

Cotas 0 ≤ θ_l ≤ 1 vía L-BFGS-B (subproblema interno); la suma a uno se maneja como
igualdad por el esquema aumentado. Se mantiene SIMPLE en M0. La parametrización softmax
queda como experimental (no es el camino principal ni bloquea tests).

Devuelve success, n_iter, final_residual, final_objective y un log de convergencia.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .base import Estimador, ResultadoEstimacion, objetivo_wls, residuo


def _Q_y_grad(A, m, W):
    Wv = None if W is None else np.asarray(W, dtype=float)

    def Q(th):
        return objetivo_wls(A, th, m, Wv)

    def gradQ(th):
        r = A @ th - m
        if Wv is None:
            return A.T @ r
        return A.T @ (Wv * r) if Wv.ndim == 1 else A.T @ (Wv @ r)

    return Q, gradQ


def _resolver_cotas(A, m, W, rho0, rho_factor, max_outer, tol_h, maxiter_inner):
    q, L = A.shape
    Q, gradQ = _Q_y_grad(A, m, W)
    theta = np.full(L, 1.0 / L)
    lam = 0.0
    rho = rho0
    h_prev = np.inf
    log = []
    n_outer = 0
    for k in range(max_outer):
        n_outer = k + 1

        def fobj(th):
            h = th.sum() - 1.0
            return Q(th) + lam * h + 0.5 * rho * h * h

        def fgrad(th):
            h = th.sum() - 1.0
            return gradQ(th) + (lam + rho * h) * np.ones(L)

        res = minimize(
            fobj, theta, jac=fgrad, bounds=[(0.0, 1.0)] * L,
            method="L-BFGS-B", options={"maxiter": maxiter_inner, "ftol": 1e-12},
        )
        theta = res.x
        h = float(theta.sum() - 1.0)
        log.append({"iter": k, "Q": float(Q(theta)), "abs_h": abs(h), "rho": rho})
        lam += rho * h
        if abs(h) > 0.25 * abs(h_prev):  # poco progreso de factibilidad -> endurece
            rho *= rho_factor
        h_prev = h
        if abs(h) <= tol_h:
            break
    # proyección final menor para garantizar simplex exacto
    theta = np.clip(theta, 0.0, None)
    s = theta.sum()
    if s > 0:
        theta = theta / s
    exito = abs(theta.sum() - 1.0) <= 1e-9
    return theta, exito, n_outer, log


def _resolver_softmax(A, m, W, maxiter_inner):
    q, L = A.shape
    Q, _ = _Q_y_grad(A, m, W)

    def fobj(eta):
        eta = eta - eta.max()
        w = np.exp(eta)
        th = w / w.sum()
        return Q(th)

    res = minimize(fobj, np.zeros(L), method="L-BFGS-B",
                   options={"maxiter": maxiter_inner, "ftol": 1e-12})
    eta = res.x - res.x.max()
    w = np.exp(eta)
    theta = w / w.sum()
    return theta, bool(res.success), int(res.nit), []


class EstimadorAugLag(Estimador):
    def __init__(
        self,
        parametrizacion: str = "cotas",
        rho0: float = 10.0,
        rho_factor: float = 10.0,
        max_outer: int = 50,
        tol_h: float = 1e-9,
        maxiter_inner: int = 200,
    ):
        if parametrizacion not in ("cotas", "softmax"):
            raise ValueError("parametrizacion debe ser 'cotas' o 'softmax'")
        self.parametrizacion = parametrizacion
        self.rho0 = rho0
        self.rho_factor = rho_factor
        self.max_outer = max_outer
        self.tol_h = tol_h
        self.maxiter_inner = maxiter_inner
        self.nombre = f"auglag-{parametrizacion}-v0"

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, dtype=float)
        m = np.asarray(m_hat, dtype=float)
        if self.parametrizacion == "softmax":
            theta, exito, nit, log = _resolver_softmax(A, m, W, self.maxiter_inner)
        else:
            theta, exito, nit, log = _resolver_cotas(
                A, m, W, self.rho0, self.rho_factor,
                self.max_outer, self.tol_h, self.maxiter_inner,
            )
        return ResultadoEstimacion(
            theta=theta,
            exito=exito,
            n_iter=nit,
            residuo_final=residuo(A, theta, m),
            objetivo_final=objetivo_wls(A, theta, m, W),
            solver=f"auglag-{self.parametrizacion}",
            extra={"log_convergencia": log, "abs_h_final": abs(float(theta.sum() - 1.0))},
        )
