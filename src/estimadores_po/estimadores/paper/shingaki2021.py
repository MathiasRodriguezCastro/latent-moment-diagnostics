"""Estrategia 0 (rival titular): estimador de Shingaki & Kuroki (2021), Caso 2.

Implementa la identificación del Teorema 2 / Algoritmo 2 del paper base (NeurIPS 2021),
confirmada contra el material suplementario (ec. A.19–A.26, B.15–B.28). Con la convención
u=(u1,u2,u3,u4)=(π11,π10,π01,π00):

  P̂x (A.19/B.15), Q̂x (A.20/B.16),  Bx := P̂x⁻¹ Q̂x,  con  S Bx = Mx S  (ec. A.26),
    Mx1 = diag(1,1,0,0)  (Yx1=1: u1,u2),   Mx0 = diag(1,0,1,0)  (Yx0=1: u1,u3).
  S = [1, p(z1|ui), p(z2|ui), p(z3|ui)]_i (A.24). Las FILAS de S son autovectores
  izquierdos COMUNES de Bx1 y Bx0; a nivel poblacional S Bx = Mx S exactamente (la
  optimización B.21 del paper tiene residuo 0 ahí). Se recupera S por diagonalización
  conjunta de Bx1, Bx0 (autovectores izq. de Bx1+γBx0, que rompe autovalores repetidos) y
  se etiqueta cada fila por (autovalor en Bx1, en Bx0) ≈ (Mx1[i], Mx0[i]); un barrido de
  permutaciones (Algoritmo 2, línea 26) confirma la etiqueta. Recuperación (B.28):
    α^x = (P̂x Ŝ⁻¹)[0,:] = (p(u1|x),…,p(u4|x)),   û = p̂(x=1)·α¹ + p̂(x=0)·α⁰.
  La validez de α^x (restricciones B.22–B.23) se asegura por proyección al simplex (en el
  paper, vía las penalizaciones del Lagrangiano aumentado).

Exacto a nivel poblacional y consistente; reproduce las medias de las Tablas 2 y C.2 del
paper (ver tests/test_shingaki2021.py). En datos reales muy mal condicionados (caso NSW,
Tabla D.1, con Condición 6 casi violada) el óptimo finito-muestral del paper depende de la
dinámica exacta de su Algoritmo 2 (init/paso/ρ no especificados) y no se reproduce punto a punto.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..base import Estimador, ResultadoEstimacion

_M1 = np.array([1.0, 1.0, 0.0, 0.0])  # diag(Mx1): Yx1=1 -> u1,u2
_M0 = np.array([1.0, 0.0, 1.0, 0.0])  # diag(Mx0): Yx0=1 -> u1,u3
_PERMS = [list(p) for p in permutations(range(4))]


def _matrices_PQ(Z, W, Y, mask):
    """P̂x (A.19/B.15) y Q̂x (A.20/B.16), 4×4, para la celda de X dada por `mask`."""
    Zx, Wx, Yx = Z[mask], W[mask], Y[mask]
    y1 = (Yx == 1)
    pz = np.array([(Zx == k).mean() for k in range(3)])
    pw = np.array([(Wx == m).mean() for m in range(3)])
    pzw = np.array([[((Zx == k) & (Wx == m)).mean() for k in range(3)] for m in range(3)])
    py1 = y1.mean()
    py1z = np.array([(y1 & (Zx == k)).mean() for k in range(3)])
    py1w = np.array([(y1 & (Wx == m)).mean() for m in range(3)])
    py1zw = np.array([[(y1 & (Zx == k) & (Wx == m)).mean() for k in range(3)] for m in range(3)])
    P, Q = np.zeros((4, 4)), np.zeros((4, 4))
    P[0, 0], P[0, 1:] = 1.0, pz
    Q[0, 0], Q[0, 1:] = py1, py1z
    for m in range(3):
        P[1 + m, 0], P[1 + m, 1:] = pw[m], pzw[m, :]
        Q[1 + m, 0], Q[1 + m, 1:] = py1w[m], py1zw[m, :]
    return P, Q


def _inv(S):
    try:
        return np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(S)


def _loss(S, B1, B0):
    R1 = S @ B1 - _M1[:, None] * S
    R0 = S @ B0 - _M0[:, None] * S
    return float(np.sum(R1 * R1) + np.sum(R0 * R0))


def _S_diag_conjunta(B1, B0, gamma: float = 0.7):
    """S por diagonalización conjunta: autovectores izq. de Bx1+γBx0 (rompe autovalores
    repetidos), normalizados a primera entrada 1 y etiquetados por (autovalor B1, B0)."""
    _, Vl = np.linalg.eig((B1 + gamma * B0).T)
    cand = []
    for j in range(4):
        v = np.real(Vl[:, j])
        v = v + (1e-9 if abs(v[0]) < 1e-9 else 0.0)
        v = v / v[0]
        lam1 = float((v @ B1 @ v) / (v @ v))
        lam0 = float((v @ B0 @ v) / (v @ v))
        cand.append((v, lam1, lam0))
    C = np.array([[(cand[j][1] - _M1[t]) ** 2 + (cand[j][2] - _M0[t]) ** 2
                   for j in range(4)] for t in range(4)])
    _, cols = linear_sum_assignment(C)
    S = np.ones((4, 4))
    for t, j in enumerate(cols):
        S[t, :] = cand[j][0]
    S[:, 0] = 1.0
    return S


def _perm_optima(S, B1, B0):
    """Confirma la etiqueta de filas eligiendo la permutación de menor pérdida (Alg. 2, l. 26)."""
    mejor, lmejor = S, np.inf
    for p in _PERMS:
        Sp = S[p, :]
        lp = _loss(Sp, B1, B0)
        if lp < lmejor:
            lmejor, mejor = lp, Sp
    return mejor


def _alpha(P, S):
    """α^x = (P̂x S⁻¹)[0,:], proyectado al simplex (validez B.22–B.23)."""
    a = np.clip((P @ _inv(S))[0, :], 0.0, None)
    s = a.sum()
    return a / s if s > 0 else np.full(4, 0.25)


def condicion_Px(X, Y, Z, W):
    """κ(P̂x1), κ(P̂x0): cercanía a violar la Condición 6 (P̂x invertible) del Teorema 2.

    Es el eje de IDENTIFICACIÓN: crece cuando el proxy es débil (δ→1/J) y →∞ si P̂x es
    singular. A diferencia de la sparsity, no mejora con más datos. Devuelve (∞,∞) si alguna
    celda de X está casi vacía.
    """
    X = np.asarray(X).astype(int); Y = np.asarray(Y).astype(int)
    Z = np.asarray(Z).astype(int); W = np.asarray(W).astype(int)
    m1, m0 = X == 1, X == 0
    if m1.sum() < 4 or m0.sum() < 4:
        return float("inf"), float("inf")
    P1, _ = _matrices_PQ(Z, W, Y, m1)
    P0, _ = _matrices_PQ(Z, W, Y, m0)
    return float(np.linalg.cond(P1)), float(np.linalg.cond(P0))


def rho_caso2(X, Y, Z, W) -> dict:
    """Diagnóstico ρ̂ (entregable C1) para el estimador del Caso 2, desde la muestra.

    Combina los dos modos de falla en escalares candidatos:
      - SPARSITY:        N_min = mín. conteo de celda (x,z,w) y n_x = mín. tamaño de brazo X.
      - IDENTIFICACIÓN:  σ_min(P̂x) (chico = casi singular) y κ(P̂x) (grande = casi singular).
    Teoría (delta-method, B.3): las entradas de P̂x son proporciones con SE ~ 1/√n_x y la
    inversión amplifica ~ 1/σ_min, así que el error de û escala ~ 1/(σ_min·√n_x); por eso
    ρ̂ = σ_min·√n_x debería predecir 1/RMSE y colapsar el fase-diagrama (n,δ). Se devuelven
    varios candidatos para contrastar empíricamente cuál colapsa mejor.
    """
    X = np.asarray(X).astype(int); Y = np.asarray(Y).astype(int)
    Z = np.asarray(Z).astype(int); W = np.asarray(W).astype(int)
    m1, m0 = X == 1, X == 0
    n1, n0 = int(m1.sum()), int(m0.sum())
    if n1 < 4 or n0 < 4:
        return {"valido": False}
    P1, _ = _matrices_PQ(Z, W, Y, m1)
    P0, _ = _matrices_PQ(Z, W, Y, m0)
    sig1 = float(np.linalg.svd(P1, compute_uv=False)[-1])
    sig0 = float(np.linalg.svd(P0, compute_uv=False)[-1])
    sigmin = min(sig1, sig0)
    kappa = max(float(np.linalg.cond(P1)), float(np.linalg.cond(P0)))
    nmin_x = min(n0, n1)
    conteos = np.bincount(X * 16 + Z * 4 + W, minlength=32)  # celdas (x,z,w)
    nmin_xzw = int(conteos.min())
    return {
        "valido": True,
        "nmin_x": nmin_x, "nmin_xzw": nmin_xzw,
        "sigmin_Px": sigmin, "kappa_Px": kappa,
        # candidatos a ρ̂ (mayor = más estable -> menor RMSE esperado)
        "rho_sig_sqrtnx": sigmin * np.sqrt(nmin_x),
        "rho_sig_sqrtcell": sigmin * np.sqrt(max(nmin_xzw, 0)),
        "rho_sqrtnx_over_k": np.sqrt(nmin_x) / kappa,
        "rho_sqrtcell_over_k": np.sqrt(max(nmin_xzw, 0)) / kappa,
    }


def _PQ_desde_probs(p, x):
    """P̂x, Q̂x (4×4) a partir del tensor de probabilidades conjuntas p[x,y,z,w] (2,2,4,4)."""
    px = p[x]                      # (Y,Z,W) = (2,4,4)
    tot = px.sum()
    if tot <= 0:
        raise np.linalg.LinAlgError("celda de X vacía")
    pz = px.sum(axis=(0, 2)) / tot          # p(z|x)
    pw = px.sum(axis=(0, 1)) / tot          # p(w|x)
    pzw = px.sum(axis=0) / tot              # p(z,w|x)  (Z,W)
    py1 = px[1].sum() / tot                 # p(y1|x)
    py1z = px[1].sum(axis=1) / tot          # p(y1,z|x)
    py1w = px[1].sum(axis=0) / tot          # p(y1,w|x)
    py1zw = px[1] / tot                     # p(y1,z,w|x)  (Z,W)
    P, Q = np.zeros((4, 4)), np.zeros((4, 4))
    P[0, 0], P[0, 1:] = 1.0, pz[:3]
    Q[0, 0], Q[0, 1:] = py1, py1z[:3]
    for m in range(3):
        P[1 + m, 0], P[1 + m, 1:] = pw[m], pzw[:3, m]
        Q[1 + m, 0], Q[1 + m, 1:] = py1w[m], py1zw[:3, m]
    return P, Q


def estimar_desde_probs(p) -> np.ndarray:
    """û=(p(u1..u4)) desde el tensor de probabilidades conjuntas p[x,y,z,w] (2,2,4,4).

    Misma identificación que estimar(X,Y,Z,W) pero a partir de probabilidades de celda; lo
    usa la inferencia bayesiana (C3), que empuja draws Dirichlet de las celdas por el estimador.
    """
    p = np.asarray(p, dtype=float).reshape(2, 2, 4, 4)
    P1, Q1 = _PQ_desde_probs(p, 1)
    P0, Q0 = _PQ_desde_probs(p, 0)
    a1, a0 = estimar_alphas(P1, Q1, P0, Q0)
    px1 = float(p[1].sum())
    u = px1 * a1 + (1.0 - px1) * a0
    s = u.sum()
    return u / s if s > 0 else np.full(4, 0.25)


def estimar_alphas(P1, Q1, P0, Q0):
    """Devuelve (α^x1, α^x0) = (p(uᵢ|x1)), (p(uᵢ|x0)) desde P̂x, Q̂x."""
    B1 = np.linalg.solve(P1, Q1)
    B0 = np.linalg.solve(P0, Q0)
    S = _perm_optima(_S_diag_conjunta(B1, B0), B1, B0)
    return _alpha(P1, S), _alpha(P0, S)


class EstimadorShingaki2021(Estimador):
    """Estimador del Caso 2 del paper base. API propia: `estimar(X,Y,Z,W)`.

    No usa el contrato genérico fit(m̂, A): construye sus matrices P̂x/Q̂x desde datos crudos
    (X,Y,Z,W) con dos proxies (Z,W).
    """

    nombre = "shingaki2021-caso2-v3"

    def estimar(self, X, Y, Z, W) -> ResultadoEstimacion:
        X = np.asarray(X).astype(int)
        Y = np.asarray(Y).astype(int)
        Z = np.asarray(Z).astype(int)
        W = np.asarray(W).astype(int)
        m1, m0 = X == 1, X == 0
        if m1.sum() < 4 or m0.sum() < 4:
            return ResultadoEstimacion(theta=np.full(4, 0.25), exito=False,
                                       solver="shingaki2021", extra={"motivo": "celda X vacía"})
        try:
            P1, Q1 = _matrices_PQ(Z, W, Y, m1)
            P0, Q0 = _matrices_PQ(Z, W, Y, m0)
            a1, a0 = estimar_alphas(P1, Q1, P0, Q0)
        except np.linalg.LinAlgError:
            return ResultadoEstimacion(theta=np.full(4, 0.25), exito=False,
                                       solver="shingaki2021", extra={"motivo": "matriz singular"})
        px1 = float(m1.mean())
        u = px1 * a1 + (1.0 - px1) * a0
        s = u.sum()
        return ResultadoEstimacion(theta=(u / s if s > 0 else np.full(4, 0.25)),
                                   exito=True, solver="shingaki2021")

    def estimar_desde_PQ(self, P1, Q1, P0, Q0, px1) -> ResultadoEstimacion:
        """Estimación a partir de matrices P̂x/Q̂x dadas (p.ej. el caso de estudio NSW)."""
        a1, a0 = estimar_alphas(np.asarray(P1, float), np.asarray(Q1, float),
                                np.asarray(P0, float), np.asarray(Q0, float))
        u = px1 * a1 + (1.0 - px1) * a0
        s = u.sum()
        return ResultadoEstimacion(theta=(u / s if s > 0 else np.full(4, 0.25)),
                                   exito=True, solver="shingaki2021")

    def fit(self, m_hat, A, W=None, **opts) -> ResultadoEstimacion:
        raise NotImplementedError(
            "EstimadorShingaki2021 usa su propia API: estimar(X, Y, Z, W) sobre datos crudos "
            "(Caso 2, dos proxies Z y W), no el contrato genérico fit(m̂, A)."
        )
