"""Bounds del conjunto identificado para un funcional ψ=c·θ (diseño §9).

Cuando la regla C2 marca "no confiable" (ρ̂ chico ⇒ identificación débil), la acción honesta
no es un IC puntual sino el INTERVALO IDENTIFICADO: el rango de ψ=c·θ sobre todos los θ del
simplex compatibles con los momentos observados (con tolerancia finito-muestral). Es un par de
LP:

    ψ_lo = min c·θ ,  ψ_hi = max c·θ    s.a.  ‖Aθ − m̂‖∞ ≤ ε,  θ ≥ 0,  1ᵀθ = 1.

ε absorbe el ruido muestral de m̂; con ε honesto (banda ∞ que contiene m con prob 1−α por
Bonferroni sobre las J celdas) el intervalo cubre la verdad aun en la zona no identificada,
donde es ancho-pero-honesto en vez de un punto engañoso.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm


def eps_honesto(m_hat, n: int, alpha: float = 0.05) -> float:
    """Radio ε de la banda ‖·‖∞ que contiene el m verdadero con prob ≥ 1−α (Bonferroni)."""
    m = np.asarray(m_hat, float)
    J = m.size
    z = norm.ppf(1.0 - alpha / (2 * J))
    se = np.sqrt(np.maximum(m * (1.0 - m), 1e-12) / n)
    return float(z * se.max())


def bounds_lp(A, m_hat, c, eps: float) -> tuple[float, float]:
    """[ψ_lo, ψ_hi] = rango de c·θ sobre {‖Aθ−m̂‖∞≤ε, θ∈simplex}. (0,1) si infactible."""
    A = np.asarray(A, float); m = np.asarray(m_hat, float); c = np.asarray(c, float)
    J, L = A.shape
    A_ub = np.vstack([A, -A])
    b_ub = np.concatenate([m + eps, eps - m])
    A_eq = np.ones((1, L)); b_eq = [1.0]
    bnds = [(0.0, 1.0)] * L
    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
    hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
    if not (lo.success and hi.success):
        return (0.0, 1.0)
    return (float(np.clip(lo.fun, 0.0, 1.0)), float(np.clip(-hi.fun, 0.0, 1.0)))


def bounds_funcional(A, m_hat, c, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Conveniencia: bounds con ε honesto derivado de (m̂, n)."""
    return bounds_lp(A, m_hat, c, eps_honesto(m_hat, n, alpha))


def _im_critico(Delta: float, smax: float, alpha: float) -> float:
    """Valor crítico de Imbens–Manski: Φ(c + Δ/smax) − Φ(−c) = 1−α (interpola entre cubrir
    el conjunto, c=z_{1−α/2}, y un punto, c=z_{1−α})."""
    from scipy.optimize import brentq
    lo, hi = norm.ppf(1 - alpha), norm.ppf(1 - alpha / 2)
    if smax <= 0:
        return hi
    f = lambda c: norm.cdf(c + Delta / smax) - norm.cdf(-c) - (1 - alpha)
    if f(lo) >= 0:
        return lo
    if f(hi) <= 0:
        return hi
    return float(brentq(f, lo, hi))


def ci_imbens_manski(A, m_hat, c, n: int, B: int, rng, alpha: float = 0.05) -> tuple[float, float]:
    """IC de Imbens–Manski (2004) para ψ=c·θ parcialmente identificado.

    Estima el conjunto identificado [ψ̂_lo, ψ̂_hi] sobre los momentos proyectados a factibilidad
    (m* = A·θ̂_CLS, ε=0) y sus desvíos muestrales por bootstrap; combina con el valor crítico que
    cubre un punto del conjunto con prob 1−α. Más ajustado que los bounds conservadores con ε.
    """
    from ..estimadores.cls import EstimadorCLS
    A = np.asarray(A, float); m_hat = np.asarray(m_hat, float); c = np.asarray(c, float)
    est = EstimadorCLS(backend="slsqp")
    th = est.fit(m_hat, A).theta
    lo_hat, hi_hat = bounds_lp(A, A @ th, c, 0.0)
    los, his = [], []
    for _ in range(B):
        mb = rng.multinomial(n, m_hat).astype(float) / n
        thb = est.fit(mb, A).theta
        lob, hib = bounds_lp(A, A @ thb, c, 0.0)
        los.append(lob); his.append(hib)
    s_lo, s_hi = float(np.std(los)), float(np.std(his))
    cc = _im_critico(hi_hat - lo_hat, max(s_lo, s_hi), alpha)
    return (float(np.clip(lo_hat - cc * s_lo, 0.0, 1.0)),
            float(np.clip(hi_hat + cc * s_hi, 0.0, 1.0)))
