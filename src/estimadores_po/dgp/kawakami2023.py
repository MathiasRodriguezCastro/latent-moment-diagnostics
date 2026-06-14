"""DGP de Kawakami, Shingaki & Kuroki (2023), Fig. 3(a) / Tabla 1 — non-compliance.

Ensayo aleatorizado con cumplimiento imperfecto e instrumento Z. Variables observadas:
asignación aleatorizada Z∈{0,1}, tratamiento RECIBIDO X∈{0,1}, outcome Y∈{0,1} y proxy
W∈{0,1,2,3}. Latentes: tipo de OUTCOME u y tipo de CUMPLIMIENTO v (16 combinaciones).

CONVENCIÓN del paper (¡opuesta a Shingaki 2021!): y1=no-enfermedad, y0=enfermedad. Acá se
codifica y0→0, y1→1. Tipos de outcome u=(Yx0,Yx1):
  u1 doomed   (0,0): Y=0 siempre;          u2 causative (0,1): Y=X
  u3 preventive (1,0): Y=1−X;              u4 immune    (1,1): Y=1 siempre
Tipos de cumplimiento v=(Xz0,Xz1):
  v1 never  (0,0): X=0;   v2 comply (0,1): X=Z;   v3 defiance (1,0): X=1−Z;   v4 always (1,1): X=1
La verdad de la Tabla 1: pr(u2)=pr(v2)=0.25, pr(u2,v2)=5/32.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Tabla 1(a): pr(u,v), filas v=1..4, columnas u=1..4
PR_UV = np.array([
    [5, 1, 1, 1],
    [1, 5, 1, 1],
    [1, 1, 5, 1],
    [1, 1, 1, 5],
], dtype=float) / 32.0  # PR_UV[v, u]

# Tabla 1(b): pr(w|u) — proxy del outcome-type. Fuerza delta (δ→1/4 ⇒ no informativo).
def proxy_w(delta: float = 0.7, J: int = 4) -> np.ndarray:
    off = (1.0 - delta) / (J - 1)
    M = np.full((4, J), off)
    for i in range(min(4, J)):
        M[i, i] = delta
    return M


PR_W_DADO_U = proxy_w(0.7)

PR_U = PR_UV.sum(axis=0)   # marginal de outcome-type = (0.25, 0.25, 0.25, 0.25)
PR_V = PR_UV.sum(axis=1)


def _X_de_v_z(v, z):
    """Tipo de cumplimiento v∈{0..3} y asignación z → tratamiento recibido X."""
    return np.select([v == 0, v == 1, v == 2, v == 3], [0, z, 1 - z, 1])


def _Y_de_u_x(u, x):
    """Tipo de outcome u∈{0..3} y tratamiento x → outcome Y (y0=0 enfermedad, y1=1 no)."""
    return np.select([u == 0, u == 1, u == 2, u == 3], [0, x, 1 - x, 1])


@dataclass
class MuestraNC:
    Z: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    W: np.ndarray
    u: np.ndarray  # latente (solo evaluación)
    v: np.ndarray  # latente
    pr_u: np.ndarray


class DGPKawakami2023:
    """Genera (Z,X,Y,W) del modelo de non-compliance con proxy del outcome (Fig. 3a)."""

    def __init__(self, pr_uv: np.ndarray | None = None, p_z1: float = 0.5, delta: float = 0.7):
        self.pr_uv = PR_UV.copy() if pr_uv is None else np.asarray(pr_uv, float)
        self.pr_uv = self.pr_uv / self.pr_uv.sum()
        self.pr_u = self.pr_uv.sum(axis=0)
        self.p_z1 = float(p_z1)
        self.delta = float(delta)
        self.pW = proxy_w(delta)               # fuerza del proxy (eje de identificación)

    def muestrear(self, n: int, rng: np.random.Generator) -> MuestraNC:
        idx = rng.choice(16, size=n, p=self.pr_uv.ravel())   # plano v*4+u
        v, u = idx // 4, idx % 4
        # W ~ pr(w|u)
        cdf = np.cumsum(self.pW, axis=1)
        r = rng.random(n)
        W = (r[:, None] >= cdf[u]).sum(axis=1)
        np.clip(W, 0, 3, out=W)
        Z = (rng.random(n) < self.p_z1).astype(int)
        X = _X_de_v_z(v, Z).astype(int)
        Y = _Y_de_u_x(u, X).astype(int)
        return MuestraNC(Z=Z, X=X, Y=Y, W=W, u=u, v=v, pr_u=self.pr_u)
