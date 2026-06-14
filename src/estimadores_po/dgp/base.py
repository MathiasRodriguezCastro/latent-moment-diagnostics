"""Interfaz de DGP y contenedor de muestra.

INVARIANTE: el tipo latente T se guarda SOLO para evaluación. Ningún estimador puede
recibirlo; los estimadores ven únicamente (m̂, A, W). El harness extrae m̂ de (X, Y, C)
vía momentos/.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.tipos import TIPOS_BINARIOS

# Arrays de tipo para vectorización: y1/y0 por índice de tipo.
_Y1 = np.array([t[0] for t in TIPOS_BINARIOS])  # (L,)
_Y0 = np.array([t[1] for t in TIPOS_BINARIOS])  # (L,)


@dataclass
class Muestra:
    """Una muestra simulada de tamaño n.

    X, Y, C: arrays observables (longitud n). t_idx: tipo latente por unidad (SOLO
    evaluación). theta0, eta, p, J: parámetros del DGP que la generó.
    """

    X: np.ndarray
    Y: np.ndarray
    C: np.ndarray
    t_idx: np.ndarray  # latente; no pasar a estimadores
    theta0: np.ndarray
    eta: np.ndarray
    p: float
    J: int

    @property
    def n(self) -> int:
        return self.X.size


class DGPBase:
    """DGP binario: tipo latente T=(Y(1),Y(0)), proxy C~P(C|T), tratamiento aleatorizado.

    Subclases definen θ0 y η; esta base se encarga del muestreo.
    """

    def __init__(self, theta0: np.ndarray, eta: np.ndarray, p: float = 0.5):
        self.theta0 = np.asarray(theta0, dtype=float)
        self.eta = np.asarray(eta, dtype=float)  # (L, J) = P(C | T)
        self.p = float(p)
        self.L, self.J = self.eta.shape
        if self.theta0.size != self.L:
            raise ValueError("theta0 y eta tienen L inconsistente")
        if not (0.0 < self.p < 1.0):
            raise ValueError(f"p debe estar en (0,1), se recibió {p}")

    def muestrear(self, n: int, rng: np.random.Generator) -> Muestra:
        # 1) tipo latente
        t_idx = rng.choice(self.L, size=n, p=self.theta0 / self.theta0.sum())
        # 2) proxy C ~ P(C | T) (vectorizado por inversa de la CDF)
        cdf = np.cumsum(self.eta, axis=1)
        u = rng.random(n)
        C = (u[:, None] >= cdf[t_idx]).sum(axis=1)
        np.clip(C, 0, self.J - 1, out=C)
        # 3) tratamiento aleatorizado, independiente de T
        X = (rng.random(n) < self.p).astype(int)
        # 4) consistencia
        y1 = _Y1[t_idx]
        y0 = _Y0[t_idx]
        Y = X * y1 + (1 - X) * y0
        return Muestra(
            X=X, Y=Y.astype(int), C=C.astype(int), t_idx=t_idx,
            theta0=self.theta0, eta=self.eta, p=self.p, J=self.J,
        )
