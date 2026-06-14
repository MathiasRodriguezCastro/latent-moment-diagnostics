"""Métricas de evaluación.

Titulares: bias/RMSE sobre FUNCIONALES y TV. El MSE por celda NO es titular (decrece
mecánicamente con K por dilución de masa). Se reportan además: cantidad de estimaciones en
frontera, residuo de momentos, violación del simplex, tasa de convergencia y MC-SE de la
cobertura.
"""

from __future__ import annotations

import numpy as np

from ..core.simplex import violacion_simplex as _violacion_simplex


# ---- funcionales (titular) -------------------------------------------------

def bias_funcional(psi_hats, psi0: float) -> float:
    psi_hats = np.asarray(psi_hats, dtype=float)
    return float(psi_hats.mean() - psi0)


def rmse_funcional(psi_hats, psi0: float) -> float:
    psi_hats = np.asarray(psi_hats, dtype=float)
    return float(np.sqrt(np.mean((psi_hats - psi0) ** 2)))


def mc_se_media(valores) -> float:
    """Error estándar de Monte Carlo de la media (para el bias): s/√R."""
    valores = np.asarray(valores, dtype=float)
    R = valores.size
    if R < 2:
        return float("nan")
    return float(valores.std(ddof=1) / np.sqrt(R))


# ---- vector (secundario) ---------------------------------------------------

def tv(theta_hat, theta0) -> float:
    """Distancia de variación total = ½ Σ|θ̂_l - θ0_l| (interpretable como probabilidad)."""
    a = np.asarray(theta_hat, dtype=float)
    b = np.asarray(theta0, dtype=float)
    return 0.5 * float(np.abs(a - b).sum())


# ---- diagnósticos por estimación ------------------------------------------

def en_frontera(theta, tol: float = 1e-6) -> int:
    """Cantidad de componentes pegadas a 0 (frontera del simplex)."""
    theta = np.asarray(theta, dtype=float)
    return int(np.sum(theta <= tol))


def residuo_momentos(A, theta, m) -> float:
    return float(np.linalg.norm(np.asarray(A) @ np.asarray(theta) - np.asarray(m)))


def violacion_simplex(theta) -> float:
    return _violacion_simplex(theta)


def tasa_convergencia(exitos) -> float:
    exitos = np.asarray(exitos, dtype=bool)
    return float(exitos.mean()) if exitos.size else float("nan")


# ---- cobertura -------------------------------------------------------------

def cobertura(cis, psi0: float) -> float:
    """Fracción de intervalos [lo,hi] (finitos) que contienen psi0."""
    cubiertos, validos = 0, 0
    for lo, hi in cis:
        if np.isfinite(lo) and np.isfinite(hi):
            validos += 1
            if lo <= psi0 <= hi:
                cubiertos += 1
    return cubiertos / validos if validos else float("nan")


def longitud_media(cis) -> float:
    largos = [hi - lo for lo, hi in cis if np.isfinite(lo) and np.isfinite(hi)]
    return float(np.mean(largos)) if largos else float("nan")


def mc_se_cobertura(cov_hat: float, R: int) -> float:
    """MC-SE de una cobertura estimada: √(p(1-p)/R)."""
    if R <= 0 or not np.isfinite(cov_hat):
        return float("nan")
    return float(np.sqrt(cov_hat * (1.0 - cov_hat) / R))
