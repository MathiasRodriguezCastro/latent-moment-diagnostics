"""DGP C, D y E del diseño (§6.3–6.5): generadores de θ0 sobre tipos latentes (a,b)=(Y(1),Y(0)).

El tipo latente multivaluado es (a,b) con a,b∈{0,…,K-1}, índice plano a*K+b, L=K². Estos
generadores producen un θ0 con estructura específica que se inyecta en DGPAbstracto(theta0=…):

  C  diagonal dominante:  π_{ab} ∝ exp(−γ|a−b|)        (tratamiento cambia poco el outcome)
  D  efecto causal raro:  masa en la diagonal + η en celdas a>b  (P{Y(1)>Y(0)}=η chico)
  E  continuo latente:    (Y0,Y1)~Normal bivariada, discretizado en K bins por cuantiles
"""

from __future__ import annotations

import numpy as np


def theta0_diagonal(K: int, gamma: float = 1.0) -> np.ndarray:
    """DGP C: π_{ab} ∝ exp(−γ|a−b|). γ grande ⇒ Y(1)≈Y(0); γ=0 ⇒ uniforme."""
    th = np.array([np.exp(-gamma * abs(a - b)) for a in range(K) for b in range(K)])
    return th / th.sum()


def theta0_efecto_raro(K: int, eta: float = 0.05, gamma: float = 2.0) -> np.ndarray:
    """DGP D: casi toda la masa en la diagonal; masa total η en celdas de mejora (a>b)."""
    diag = np.array([1.0 if a == b else 0.0 for a in range(K) for b in range(K)])
    mejora = np.array([np.exp(-gamma * abs(a - b)) if a > b else 0.0
                       for a in range(K) for b in range(K)])
    diag /= diag.sum()
    mejora = mejora / mejora.sum() if mejora.sum() > 0 else mejora
    th = (1 - eta) * diag + eta * mejora
    return th / th.sum()


def theta0_continuo(K: int, rho: float = 0.5, sigma=(1.0, 1.0), mu=(0.0, 0.5),
                    n_mc: int = 200_000, seed: int = 0) -> np.ndarray:
    """DGP E: (Y0,Y1) normal bivariada (corr ρ), discretizado en K bins por cuantiles."""
    rng = np.random.default_rng(seed)
    s0, s1 = sigma
    cov = np.array([[s0 ** 2, rho * s0 * s1], [rho * s0 * s1, s1 ** 2]])
    draws = rng.multivariate_normal([mu[0], mu[1]], cov, size=n_mc)  # cols: Y0, Y1
    Y0, Y1 = draws[:, 0], draws[:, 1]
    bordes = np.quantile(np.concatenate([Y0, Y1]), np.linspace(0, 1, K + 1))[1:-1]
    b = np.clip(np.digitize(Y0, bordes), 0, K - 1)   # bin de Y0
    a = np.clip(np.digitize(Y1, bordes), 0, K - 1)   # bin de Y1
    th = np.bincount(a * K + b, minlength=K * K).astype(float)
    return th / th.sum()
