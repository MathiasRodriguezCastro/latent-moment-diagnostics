"""Matriz de mezcla A (ORÁCULO) del caso binario y sus diagnósticos.

La relación de momentos poblacional es  m = A(η) · θ, con θ = (π11, π10, π01, π00)
(ver core.tipos). En M0, η = P(C | T) es CONOCIDO (lo genera el DGP); por eso A es la
matriz oráculo, no estimada. La interfaz queda lista para que, más adelante, se pase un
η̂ estimado y se obtenga Â = construir_A(η̂).

Construcción de la fila (x, y, c) y la columna t = (y1, y0):

    A[(x,y,c), t] = P(X=x) · 1{ y = x·y1 + (1-x)·y0 } · P(C=c | T=t).

Es decir: el tratamiento se asigna con prob. P(X=x) (aleatorizado, indep. de T),
consistencia fija el outcome observado y, y el proxy se emite según η.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tipos import TIPOS_BINARIOS, L_BINARIO, filas_observables, n_filas_observables


def construir_eta(J: int, delta: float, L: int = L_BINARIO) -> np.ndarray:
    """Mecanismo proxy η = P(C | T), de forma (L, J).

    Cada tipo t tiene una categoría preferida (t % J) que recibe masa `delta`; el resto
    (1-delta)/(J-1) se reparte uniforme entre las demás. `delta` es la fuerza del proxy:
    delta → 1/J  => proxy no informativo (identificación débil);
    delta → 1    => proxy fuerte (identificación fuerte).
    """
    if J < 1:
        raise ValueError(f"J debe ser >= 1, se recibió {J}")
    if not (0.0 < delta <= 1.0):
        raise ValueError(f"delta debe estar en (0, 1], se recibió {delta}")
    if J == 1:
        return np.ones((L, 1))
    off = (1.0 - delta) / (J - 1)
    eta = np.full((L, J), off)
    for i in range(L):
        eta[i, i % J] = delta
    return eta


def construir_A(eta: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Matriz de mezcla oráculo A de forma (4J, L) con P(X=1)=p.

    Las filas siguen el orden de core.tipos.filas_observables(J); las columnas, el orden
    de core.tipos.TIPOS_BINARIOS.
    """
    eta = np.asarray(eta, dtype=float)
    L, J = eta.shape
    if L != L_BINARIO:
        raise ValueError(f"eta debe tener {L_BINARIO} filas (tipos), tiene {L}")
    if not (0.0 < p < 1.0):
        raise ValueError(f"p = P(X=1) debe estar en (0,1), se recibió {p}")

    filas = filas_observables(J)
    A = np.zeros((n_filas_observables(J), L))
    px = {0: 1.0 - p, 1: p}
    for r, (x, y, c) in enumerate(filas):
        for t_idx, (y1, y0) in enumerate(TIPOS_BINARIOS):
            y_obs = x * y1 + (1 - x) * y0
            if y_obs == y:
                A[r, t_idx] = px[x] * eta[t_idx, c]
    return A


@dataclass
class DiagnosticosMezcla:
    """Espectro y condición de A (o de AᵀWA). Se reporta el espectro, no un solo número."""

    rango_numerico: int
    tol_rango: float
    sigma_max: float
    sigma_mediana: float
    sigma_min_pos: float
    kappa: float                 # cond. de A = sigma_max / sigma_min_pos
    kappa_ponderada: float       # cond. de AᵀWA (= kappa(A)^2 si W=I); NaN si no se pide
    valores_singulares: np.ndarray

    def como_dict(self) -> dict:
        return {
            "rango_numerico": self.rango_numerico,
            "tol_rango": self.tol_rango,
            "sigma_max": self.sigma_max,
            "sigma_mediana": self.sigma_mediana,
            "sigma_min_pos": self.sigma_min_pos,
            "kappa": self.kappa,
            "kappa_ponderada": self.kappa_ponderada,
        }


def diagnosticos_mezcla(
    A: np.ndarray,
    W: np.ndarray | None = None,
    tol_rango: float | None = None,
) -> DiagnosticosMezcla:
    """Rango numérico, espectro de valores singulares y condición de A.

    El rango numérico usa una tolerancia FIJA de antemano: si no se pasa `tol_rango`,
    se usa max(A.shape)·eps·σ_max (regla estándar de numpy). σ_min_pos es el menor valor
    singular por encima de esa tolerancia. Si se pasa W (pesos de fila), se reporta además
    la condición de AᵀWA.
    """
    A = np.asarray(A, dtype=float)
    sv = np.linalg.svd(A, compute_uv=False)
    sigma_max = float(sv[0]) if sv.size else 0.0
    if tol_rango is None:
        tol_rango = max(A.shape) * np.finfo(float).eps * sigma_max
    positivos = sv[sv > tol_rango]
    rango = int(positivos.size)
    sigma_min_pos = float(positivos[-1]) if rango > 0 else float("nan")
    sigma_mediana = float(np.median(sv)) if sv.size else float("nan")
    kappa = sigma_max / sigma_min_pos if rango > 0 else float("inf")

    kappa_ponderada = float("nan")
    if W is not None:
        Wv = np.asarray(W, dtype=float)
        if Wv.ndim == 1:
            AtWA = A.T @ (Wv[:, None] * A)
        else:
            AtWA = A.T @ Wv @ A
        ev = np.linalg.eigvalsh(AtWA)
        ev_pos = ev[ev > tol_rango**2]
        kappa_ponderada = (
            float(ev.max() / ev_pos.min()) if ev_pos.size > 0 else float("inf")
        )

    return DiagnosticosMezcla(
        rango_numerico=rango,
        tol_rango=float(tol_rango),
        sigma_max=sigma_max,
        sigma_mediana=sigma_mediana,
        sigma_min_pos=sigma_min_pos,
        kappa=kappa,
        kappa_ponderada=kappa_ponderada,
        valores_singulares=sv,
    )
