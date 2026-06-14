"""Estimador de pr(u) (tipos de outcome) — Kawakami, Shingaki & Kuroki (2023), Teorema 1.

Non-compliance con instrumento Z y proxy W del outcome. Replica el método del paper:
matrices P̂x, Q̂x (4×2, ec. 6–10) y la relación  Θ_x^T Δ Θ_x^{-T} P̂_x = Q̂_x  (Δ=diag(1,1,0,0)),
con Θ_x0, Θ_x1 compartiendo 12 parámetros (ec. 15–16; Θ_x1 = Θ_x0 con filas 1,2 permutadas).
Se estima Θ por optimización con cotas (Lagrangiano aumentado del paper; acá multi-start +
restricción de validez de e=Θ_x^{-T}P̂_x[:,0]∈[0,1]); recuperación (ec. 18):
    pr(u|x) = Θ_x^{-T} P̂_x[:,0];   pr(u) = p̂(x0)·pr(u|x0) + p̂(x1)·pr(u|x1).
La verdad pr(u_i)=0.25 (Tabla 1) se reproduce; ver tests/test_kawakami2023.py.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..base import Estimador, ResultadoEstimacion

_DELTA = np.diag([1.0, 1.0, 0.0, 0.0])
_SWAP = [0, 2, 1, 3]   # Θ_x1 = Θ_x0 con filas 1,2 permutadas (ec. 16)


def _matrices_PQ(Z, X, Y, W, x):
    mask = X == x
    nx = int(mask.sum())
    Zx, Yx, Wx = Z[mask], Y[mask], W[mask]
    z0 = (Zx == 0)
    y0 = (Yx == 0)
    P, Q = np.zeros((4, 2)), np.zeros((4, 2))
    P[0, 0], P[0, 1] = 1.0, z0.mean()
    Q[0, 0], Q[0, 1] = y0.mean(), (y0 & z0).mean()
    for k in range(3):                    # w1,w2,w3 = W==0,1,2
        wk = (Wx == k)
        P[1 + k, 0], P[1 + k, 1] = wk.mean(), (wk & z0).mean()
        Q[1 + k, 0], Q[1 + k, 1] = (y0 & wk).mean(), (y0 & wk & z0).mean()
    return P, Q, nx


def condicion_nc(Z, X, Y, W):
    """κ(P̂x|Q̂x), σ_min y n_x mínimos: cercanía a violar la Condición (iii) del Teorema 1
    (matrices invertibles). Eje de identificación del setting de non-compliance."""
    Z = np.asarray(Z).astype(int); X = np.asarray(X).astype(int)
    Y = np.asarray(Y).astype(int); W = np.asarray(W).astype(int)
    m1 = X == 1
    if m1.sum() < 8 or (~m1).sum() < 8:
        return float("inf"), 0.0, 0
    kappas, sigs = [], []
    for x in (0, 1):
        P, Q, _ = _matrices_PQ(Z, X, Y, W, x)
        M = np.hstack([P, Q])                       # 4×4 = [Px | Qx]
        kappas.append(float(np.linalg.cond(M)))
        sigs.append(float(np.linalg.svd(M, compute_uv=False)[-1]))
    return max(kappas), min(sigs), int(min(m1.sum(), (~m1).sum()))


def rho_nc(Z, X, Y, W) -> dict:
    """ρ̂ = σ_min(P̂x|Q̂x)·√n_x para non-compliance (misma forma que en Shingaki)."""
    kappa, sigmin, nmin_x = condicion_nc(Z, X, Y, W)
    return {"kappa": kappa, "sigmin": sigmin, "nmin_x": nmin_x,
            "rho_sig_sqrtnx": sigmin * np.sqrt(max(nmin_x, 0))}


def _theta_de_params(p):
    """Θ_x0 y Θ_x1 (4×4) desde los 12 parámetros p (4×3)."""
    T0 = np.hstack([np.ones((4, 1)), p.reshape(4, 3)])
    return T0, T0[_SWAP, :]


def _inv_T(M):
    try:
        return np.linalg.inv(M).T
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M).T


def _alpha(T, P):
    return (_inv_T(T) @ P[:, 0])


def _resolver(P0, Q0, P1, Q1, S0):
    def desemp(x):
        return x.reshape(4, 3)

    def obj(x):
        p = desemp(x)
        T0, T1 = _theta_de_params(p)
        r = 0.0
        for T, P, Q in ((T0, P0, Q0), (T1, P1, Q1)):
            G = T.T @ _DELTA @ _inv_T(T)        # Θ^T Δ Θ^{-T}
            R = G @ P - Q
            r += float(np.sum(R * R))
        return r

    def valid(x):       # e = Θ_x^{-T} P_x[:,0] ∈ [0,1] para ambos x (8 valores), apilado
        p = desemp(x)
        T0, T1 = _theta_de_params(p)
        return np.concatenate([_alpha(T0, P0), _alpha(T1, P1)])

    cons = [{"type": "ineq", "fun": lambda x: valid(x)},
            {"type": "ineq", "fun": lambda x: 1.0 - valid(x)}]
    res = minimize(obj, S0.ravel(), method="SLSQP", constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-12})
    return desemp(res.x), float(obj(res.x))


class EstimadorKawakami2023(Estimador):
    """pr(u) en non-compliance (Teorema 1). API propia: estimar(Z,X,Y,W)."""

    nombre = "kawakami2023-pru-v1"

    def __init__(self, n_starts: int = 24):
        self.n_starts = n_starts

    def estimar(self, Z, X, Y, W, rng=None) -> ResultadoEstimacion:
        Z = np.asarray(Z).astype(int); X = np.asarray(X).astype(int)
        Y = np.asarray(Y).astype(int); W = np.asarray(W).astype(int)
        rng = rng or np.random.default_rng(0)
        m1 = X == 1
        if m1.sum() < 8 or (~m1).sum() < 8:
            return ResultadoEstimacion(theta=np.full(4, 0.25), exito=False, solver="kawakami2023")
        P0, Q0, n0 = _matrices_PQ(Z, X, Y, W, 0)
        P1, Q1, n1 = _matrices_PQ(Z, X, Y, W, 1)
        mejor, mejor_obj, mejor_a = None, np.inf, None
        for _ in range(self.n_starts):
            S0 = rng.uniform(-1.0, 1.0, (4, 3))
            try:
                p, o = _resolver(P0, Q0, P1, Q1, S0)
            except np.linalg.LinAlgError:
                continue
            T0, T1 = _theta_de_params(p)
            a0, a1 = _alpha(T0, P0), _alpha(T1, P1)
            if np.all(a0 > -1e-6) and np.all(a1 > -1e-6) and np.all(a0 < 1 + 1e-6) and o < mejor_obj:
                mejor, mejor_obj, mejor_a = p, o, (a0, a1)
        if mejor is None:
            return ResultadoEstimacion(theta=np.full(4, 0.25), exito=False, solver="kawakami2023")
        px1 = float(m1.mean())
        a0, a1 = mejor_a
        u = px1 * np.clip(a1, 0, None) + (1 - px1) * np.clip(a0, 0, None)
        s = u.sum()
        return ResultadoEstimacion(theta=(u / s if s > 0 else np.full(4, 0.25)),
                                   exito=True, objetivo_final=mejor_obj, solver="kawakami2023")

    def fit(self, m_hat, A, W=None, **opts):
        raise NotImplementedError("Usar estimar(Z, X, Y, W).")
