"""Estrategias de estabilización E5–E8 y E11 del diseño (§4.6–4.8, 4.11).

Todas resuelven el problema de momentos restringido al simplex agregando un término que
encoge el OBSERVABLE (smoothing de momentos) o el TARGET (regularización del vector latente):

  E5  smoothing Dirichlet de momentos:  m̃_j = (N_j+α)/(n+αq)   (encoge m̂)
  E6  ridge hacia una base θ0:          + λ‖θ−θ0‖²            (encoge θ)
  E7  máxima entropía:                  − λ·H(θ)               (premia entropía)
  E8  suavidad ordinal (Laplaciano/TV): + λ·‖Dθ‖²  o  λ·‖Dθ‖₁  (celdas vecinas en la grilla K×K)
  E11 pesos robustos:                   W_jj = min(1/Var(m̂_j), w_max)

Distinguir smoothing de momentos (E5) de regularización del latente (E6–E8) es justamente lo
que el diseño quiere medir (§4.6). Resueltos con cvxpy (convexos).
"""

from __future__ import annotations

import numpy as np

from .base import Estimador, ResultadoEstimacion, objetivo_wls, residuo
from .cls import EstimadorCLS

try:
    import cvxpy as cp
    _TIENE_CVXPY = True
except Exception:  # pragma: no cover
    _TIENE_CVXPY = False


def _sqrt_w(W, q):
    if W is None:
        return np.ones(q)
    Wv = np.asarray(W, dtype=float)
    return np.sqrt(Wv if Wv.ndim == 1 else np.diag(Wv))


def _resolver_convexo(A, m, W, penalizacion):
    """min ½‖Aθ−m‖²_W + penalizacion(θ) s.a. θ≥0, 1ᵀθ=1. `penalizacion`: θ(cvxpy)→expr."""
    q, L = A.shape
    sw = _sqrt_w(W, q)
    theta = cp.Variable(L, nonneg=True)
    obj = 0.5 * cp.sum_squares(cp.multiply(sw, A @ theta - m)) + penalizacion(theta)
    prob = cp.Problem(cp.Minimize(obj), [cp.sum(theta) == 1])
    prob.solve()
    exito = prob.status in ("optimal", "optimal_inaccurate") and theta.value is not None
    th = np.asarray(theta.value, float) if exito else np.full(L, 1.0 / L)
    return np.clip(th, 0.0, None) / max(np.clip(th, 0.0, None).sum(), 1e-12), exito


def operador_diferencias(K: int) -> np.ndarray:
    """D para una grilla K×K de tipos (a,b), índice a*K+b: filas (a+1,b)-(a,b) y (a,b+1)-(a,b)."""
    filas = []
    for a in range(K):
        for b in range(K):
            i = a * K + b
            if a + 1 < K:
                r = np.zeros(K * K); r[(a + 1) * K + b] = 1.0; r[i] = -1.0; filas.append(r)
            if b + 1 < K:
                r = np.zeros(K * K); r[a * K + (b + 1)] = 1.0; r[i] = -1.0; filas.append(r)
    return np.array(filas)


class EstimadorSmoothingDirichlet(Estimador):
    """E5: encoge los momentos observados antes de invertir (requiere n por opts)."""

    def __init__(self, alpha: float = 0.5, backend: str = "cvxpy"):
        self.alpha = alpha
        self.cls = EstimadorCLS(backend=backend)
        self.nombre = f"e5-smoothDir-a{alpha}"

    def fit(self, m_hat, A, W=None, n=None, **opts) -> ResultadoEstimacion:
        m = np.asarray(m_hat, float)
        if n is None:
            n = 1.0 / max(m[m > 0].min(), 1e-9)  # estimación grosera si no se pasa n
        q = m.size
        m_tilde = (n * m + self.alpha) / (n + self.alpha * q)
        r = self.cls.fit(m_tilde, A, W)
        r.solver = self.nombre
        return r


class EstimadorRidge(Estimador):
    """E6: regularización ridge hacia θ0 (uniforme por defecto)."""

    def __init__(self, lam: float = 1e-3, theta0=None):
        self.lam = lam
        self.theta0 = theta0
        self.nombre = f"e6-ridge-l{lam}"

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, float); m = np.asarray(m_hat, float)
        L = A.shape[1]
        th0 = np.full(L, 1.0 / L) if self.theta0 is None else np.asarray(self.theta0, float)
        th, ok = _resolver_convexo(A, m, W, lambda t: self.lam * cp.sum_squares(t - th0))
        return ResultadoEstimacion(theta=th, exito=ok, residuo_final=residuo(A, th, m),
                                   objetivo_final=objetivo_wls(A, th, m, W), solver=self.nombre)


class EstimadorMaxEntropia(Estimador):
    """E7: penalización que PREMIA entropía (convención de máx-entropía)."""

    def __init__(self, lam: float = 1e-3):
        self.lam = lam
        self.nombre = f"e7-maxent-l{lam}"

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, float); m = np.asarray(m_hat, float)
        th, ok = _resolver_convexo(A, m, W, lambda t: -self.lam * cp.sum(cp.entr(t)))
        return ResultadoEstimacion(theta=th, exito=ok, residuo_final=residuo(A, th, m),
                                   objetivo_final=objetivo_wls(A, th, m, W), solver=self.nombre)


class EstimadorSuavidad(Estimador):
    """E8: suavidad entre celdas vecinas de la grilla K×K (solo outcome ordinal)."""

    def __init__(self, lam: float = 1e-3, K: int = 2, tipo: str = "laplaciano"):
        self.lam = lam
        self.K = K
        self.tipo = tipo
        self.D = operador_diferencias(K)
        self.nombre = f"e8-suav-{tipo}-l{lam}"

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, float); m = np.asarray(m_hat, float)
        D = self.D
        if self.tipo == "tv":
            pen = lambda t: self.lam * cp.norm1(D @ t)
        else:
            pen = lambda t: self.lam * cp.sum_squares(D @ t)
        th, ok = _resolver_convexo(A, m, W, pen)
        return ResultadoEstimacion(theta=th, exito=ok, residuo_final=residuo(A, th, m),
                                   objetivo_final=objetivo_wls(A, th, m, W), solver=self.nombre)


class EstimadorPooling(Estimador):
    """E9: agrupa celdas OBSERVABLES raras (conteo < c_min) en una sola antes de estimar.

    Mergea filas de A y entradas de m̂ (la relación (A_i+A_j)θ = m_i+m_j sigue válida), de modo
    que el estimando θ NO cambia y la comparación pooled-vs-desagregado es directa. Gana
    estabilidad (momentos menos sparse) a costa de menos ecuaciones de identificación.
    """

    def __init__(self, c_min: float = 10.0, backend: str = "cvxpy"):
        self.c_min = c_min
        self.cls = EstimadorCLS(backend=backend)
        self.nombre = f"e9-pooling-cmin{c_min:g}"

    def fit(self, m_hat, A, W=None, n=None, **opts) -> ResultadoEstimacion:
        A = np.asarray(A, float); m = np.asarray(m_hat, float)
        if n is None:
            n = 1.0 / max(m[m > 0].min(), 1e-9)
        raras = (n * m) < self.c_min
        if raras.sum() <= 1:
            r = self.cls.fit(m, A)
        else:
            A_new = np.vstack([A[~raras], A[raras].sum(axis=0, keepdims=True)])
            m_new = np.concatenate([m[~raras], [m[raras].sum()]])
            r = self.cls.fit(m_new, A_new)
            r.residuo_final = residuo(A, r.theta, m)
        r.solver = self.nombre
        return r


class EstimadorPesosRobustos(Estimador):
    """E11: pesos inversos de varianza truncados (CLS con W). Requiere n por opts."""

    def __init__(self, w_max: float = 1e4, backend: str = "cvxpy"):
        self.w_max = w_max
        self.cls = EstimadorCLS(backend=backend)
        self.nombre = f"e11-pesos-wmax{w_max:g}"

    def fit(self, m_hat, A, W=None, n=None, **opts) -> ResultadoEstimacion:
        m = np.asarray(m_hat, float)
        if n is None:
            n = 1.0 / max(m[m > 0].min(), 1e-9)
        var = np.maximum(m * (1.0 - m), 1e-12) / n
        Wrob = np.minimum(1.0 / var, self.w_max)
        r = self.cls.fit(m, A, Wrob)
        r.solver = self.nombre
        return r
