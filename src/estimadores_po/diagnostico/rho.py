"""Escalar diagnóstico ρ̂ (PRELIMINAR, M0).

Entregable C1 del proyecto: un escalar computable de los datos que combine sparsity
(conteo mínimo esperado por celda, N_min) con identificación débil (espectro/condición de A)
y prediga la ruptura del estimador. En M0 todavía no se calibra ni se colapsa el fase-
diagrama; solo se EXPONEN las columnas candidatas para guardarlas en los CSV y estudiarlas:

    √(N_min) · σ_min⁺(A),      N_min / κ(A),      ESS · (σ_min⁺(A))².

N_min = n · mín_celda P̂(X,Y,C) (conteo mínimo esperado por celda observable).
ESS = tamaño efectivo de muestra; en M0, sin pesos, ESS = n.
"""

from __future__ import annotations

import numpy as np

from ..core.mezcla import diagnosticos_mezcla


def columnas_rho(A, n: int, m, ess: float | None = None) -> dict:
    """Columnas candidatas de ρ̂ a partir de A (oráculo) y los momentos observados m̂."""
    m = np.asarray(m, dtype=float)
    diag = diagnosticos_mezcla(A)
    sigma_min = diag.sigma_min_pos
    kappa = diag.kappa
    N_min = float(n) * float(m.min())
    if ess is None:
        ess = float(n)

    sqrt_Nmin_sigmin = np.sqrt(max(N_min, 0.0)) * sigma_min
    Nmin_over_kappa = N_min / kappa if np.isfinite(kappa) and kappa > 0 else float("nan")
    ess_sigmin2 = ess * sigma_min**2

    return {
        "rho_sqrtNmin_sigmin": float(sqrt_Nmin_sigmin),
        "rho_Nmin_over_kappa": float(Nmin_over_kappa),
        "rho_ess_sigmin2": float(ess_sigmin2),
        "N_min": N_min,
        "ess": float(ess),
        "sigma_min_pos": float(sigma_min),
        "kappa": float(kappa),
        "rango_numerico": diag.rango_numerico,
        "sigma_max": float(diag.sigma_max),
        "sigma_mediana": float(diag.sigma_mediana),
    }
