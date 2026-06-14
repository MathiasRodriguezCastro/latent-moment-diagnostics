"""Extensiones continuas del diseño (§2.4–2.5, §6.6): outcome por umbrales y tratamiento
continuo por pares de dosis. Ambas reducen el problema continuo al framework m=Aθ:

  - UMBRALES (outcome continuo): para (τ1,τ0), el tipo binario es (1{Y(1)≤τ1}, 1{Y(0)≤τ0});
    θ(τ1,τ0)=P{Y(1)≤τ1, Y(0)≤τ0}. Cada F_rs es a su vez una conjunta contrafactual: el umbral
    REORGANIZA el problema, no lo simplifica (Obs. 1 del diseño).
  - DOSIS (tratamiento continuo X): se estudian PARES (x_r,x_s); el tipo es (bin(Y(x_r)),
    bin(Y(x_s))) ∈ K². Evita la explosión K^B de la conjunta de todas las dosis.

También se compara binning por cuantiles vs uniforme (§10.6): los cuantiles reducen celdas vacías.
"""

from __future__ import annotations

import numpy as np


def potenciales_continuos(n, rho=0.5, mu=(0.0, 0.5), sigma=(1.0, 1.0), seed=0):
    """(Y0, Y1) normales bivariadas con correlación ρ."""
    rng = np.random.default_rng(seed)
    s0, s1 = sigma
    cov = np.array([[s0 ** 2, rho * s0 * s1], [rho * s0 * s1, s1 ** 2]])
    d = rng.multivariate_normal([mu[0], mu[1]], cov, size=n)
    return d[:, 0], d[:, 1]


def bordes_uniformes(vals, K):
    lo, hi = np.min(vals), np.max(vals)
    return np.linspace(lo, hi, K + 1)[1:-1]


def bordes_cuantiles(vals, K):
    return np.quantile(vals, np.linspace(0, 1, K + 1))[1:-1]


def _binear(v, bordes, K):
    return np.clip(np.digitize(v, bordes), 0, K - 1)


def theta0_binned(Y0, Y1, K, bordes):
    """θ0 sobre tipos (a,b)=(bin(Y1),bin(Y0)), índice a*K+b, dados bordes de bins compartidos."""
    a, b = _binear(Y1, bordes, K), _binear(Y0, bordes, K)
    th = np.bincount(a * K + b, minlength=K * K).astype(float)
    return th / th.sum()


def theta0_umbral(Y0, Y1, tau0, tau1):
    """Binario (a,b)=(1{Y1≤τ1}, 1{Y0≤τ0}) en orden (π11,π10,π01,π00)."""
    a = (Y1 <= tau1).astype(int)   # 1 si Y1≤τ1
    b = (Y0 <= tau0).astype(int)
    # orden (π11,π10,π01,π00): índice = (1-a)*2 + (1-b) NO; usar mapa explícito
    idx = np.where((a == 1) & (b == 1), 0,
          np.where((a == 1) & (b == 0), 1,
          np.where((a == 0) & (b == 1), 2, 3)))
    th = np.bincount(idx, minlength=4).astype(float)
    return th / th.sum()


def theta0_dosis_par(x_r, x_s, K, beta=1.0, sigma_u=1.0, sigma_e=0.4,
                     n_mc=200_000, seed=0, modo="cuantiles"):
    """DGP F: respuesta Y(x)=β·x+U+ε (U compartido entre dosis ⇒ correlación). θ0 del par
    (bin(Y(x_r)), bin(Y(x_s))) sobre K²."""
    rng = np.random.default_rng(seed)
    U = rng.normal(0, sigma_u, n_mc)
    Yr = beta * x_r + U + rng.normal(0, sigma_e, n_mc)
    Ys = beta * x_s + U + rng.normal(0, sigma_e, n_mc)
    pool = np.concatenate([Yr, Ys])
    bordes = bordes_cuantiles(pool, K) if modo == "cuantiles" else bordes_uniformes(pool, K)
    return theta0_binned(Ys, Yr, K, bordes)   # (a,b)=(bin Y(x_r), bin Y(x_s))


def tasa_celdas_vacias_binning(Y0, Y1, K, modo, n_sub):
    """Fracción de celdas K² vacías al binnear una submuestra de tamaño n_sub (§10.6)."""
    bordes = bordes_cuantiles(np.concatenate([Y0, Y1]), K) if modo == "cuantiles" \
        else bordes_uniformes(np.concatenate([Y0, Y1]), K)
    a, b = _binear(Y1[:n_sub], bordes, K), _binear(Y0[:n_sub], bordes, K)
    conteos = np.bincount(a * K + b, minlength=K * K)
    return float(np.mean(conteos == 0))
