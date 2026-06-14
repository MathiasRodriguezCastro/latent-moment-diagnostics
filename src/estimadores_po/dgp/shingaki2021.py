"""DGP del Caso 2 de Shingaki & Kuroki (2021), Tabla 1 — banco de validación del estimador.

Variables: tratamiento X∈{0,1}, outcome Y∈{0,1}, dos proxies Z,W∈{1,2,3,4} y un tipo
latente U∈{u1,u2,u3,u4} (NO observado). Con la convención del paper, el tipo es la
respuesta potencial (Yx1, Yx0):
    u1=(1,1) doomed,  u2=(1,0) causativo (PNS),  u3=(0,1) preventivo,  u4=(0,0) inmune,
que coincide exactamente con el orden θ=(π11,π10,π01,π00) de core.tipos.

Verdad de la Tabla 1: p(U)=1/4 cada uno ⇒ p(u2)=PNS=0.25 y p(u2)−p(u3)=0
(números objetivo de la Tabla 2 del paper).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- Tabla 1 del paper -------------------------------------------------------
def proxy_diagonal(delta: float, J: int = 4, L: int = 4) -> np.ndarray:
    """Mecanismo proxy P(·|U) de forma (L,J): masa `delta` en la categoría del tipo,
    (1-delta)/(J-1) en el resto. `delta` es la FUERZA del proxy (eje de identificación):
    delta=0.7 reproduce las Tablas 1/C.1; delta→1/J = proxy no informativo, con lo que
    P̂x se vuelve singular y la Condición 6 del Teorema 2 (P̂x invertible) deja de cumplirse.
    """
    if not (0.0 < delta <= 1.0):
        raise ValueError(f"delta debe estar en (0,1], se recibió {delta}")
    off = (1.0 - delta) / (J - 1)
    M = np.full((L, J), off)
    for i in range(min(L, J)):
        M[i, i] = delta
    return M


# (a) p(Z=z | U) y (b) p(W=w | U) — proxy fuerte delta=0.7 = Tablas 1(a)/(b)
P_Z_DADO_U = proxy_diagonal(0.7)
P_W_DADO_U = proxy_diagonal(0.7)

# (c) p(Y=1 | X, U)   columnas [X=1, X=0]  (determinístico: U es el tipo de respuesta)
P_Y1_DADO_XU = np.array([
    [1, 1],   # u1 doomed
    [1, 0],   # u2 causativo
    [0, 1],   # u3 preventivo
    [0, 0],   # u4 inmune
], dtype=float)

# (d) p(X=1 | W, U)   filas U=1..4, columnas W=1..4
P_X1_DADO_WU = np.array([
    [21 / 46, 18 / 43, 18 / 43, 18 / 43],
    [9 / 34, 21 / 71, 9 / 34, 9 / 34],
    [9 / 34, 9 / 34, 21 / 71, 9 / 34],
    [9 / 34, 9 / 34, 9 / 34, 21 / 71],
], dtype=float)

# (e) p(U)
P_U = np.array([1, 1, 1, 1], dtype=float) / 4.0

# Verdad de tipos latentes en orden (u1,u2,u3,u4) = (π11,π10,π01,π00)
THETA0_PAPER = P_U.copy()


@dataclass
class MuestraSK:
    """Muestra del Caso 2: observables (X,Y,Z,W) + U latente (solo evaluación)."""

    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray  # categorías 0..3 (z1..z4)
    W: np.ndarray  # categorías 0..3 (w1..w4)
    U: np.ndarray  # latente; no usar en estimación
    theta0: np.ndarray

    @property
    def n(self) -> int:
        return self.X.size


def _categorica(rng: np.random.Generator, P_rows: np.ndarray) -> np.ndarray:
    """Una muestra por fila de P_rows (n,K); devuelve índices 0..K-1."""
    cdf = np.cumsum(P_rows, axis=1)
    u = rng.random(P_rows.shape[0])
    idx = (u[:, None] >= cdf).sum(axis=1)
    return np.clip(idx, 0, P_rows.shape[1] - 1)


class DGPShingaki2021:
    """Generador del Caso 2. `p_U` fija la verdad de tipos; `delta` la fuerza del proxy
    (eje de identificación). delta=0.7 reproduce las Tablas 1/C.1 del paper."""

    def __init__(self, p_U: np.ndarray | None = None, delta: float = 0.7):
        self.p_U = P_U.copy() if p_U is None else np.asarray(p_U, dtype=float)
        self.theta0 = self.p_U / self.p_U.sum()
        self.delta = float(delta)
        self.pZ = proxy_diagonal(delta)
        self.pW = proxy_diagonal(delta)

    def muestrear(self, n: int, rng: np.random.Generator) -> MuestraSK:
        U = rng.choice(4, size=n, p=self.theta0)
        W = _categorica(rng, self.pW[U])             # ∝ p(W|U)
        Z = _categorica(rng, self.pZ[U])             # ∝ p(Z|U), Z⊥X|U
        pX1 = P_X1_DADO_WU[U, W]                       # p(X=1|W,U)
        X = (rng.random(n) < pX1).astype(int)
        Y = P_Y1_DADO_XU[U, np.where(X == 1, 0, 1)].astype(int)  # determinístico
        return MuestraSK(X=X, Y=Y, Z=Z, W=W, U=U, theta0=self.theta0)
