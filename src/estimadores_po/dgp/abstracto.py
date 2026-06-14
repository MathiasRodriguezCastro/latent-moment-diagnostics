"""DGP abstracto del problema de momentos m = A·θ (diseño §3), para escalar L = K² tipos.

Permite probar si el escalar ρ̂ sigue colapsando el fase-diagrama al CRECER el número de
tipos latentes (más allá del estimador binario de Shingaki, que es K=2). Es el setting
"oráculo": A es conocida (no estimada), así que aísla la interacción sparsity × condición
sin ruido de Â. La mezcla genérica tiene una categoría observable preferida por tipo, con
masa `delta` (fuerza del proxy / identificación); δ→1/J vuelve A singular.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def construir_mezcla_generica(L: int, J: int, delta: float) -> np.ndarray:
    """Matriz de mezcla A (J×L), columna-estocástica: A[pref(l), l]=δ, resto (1-δ)/(J-1).

    pref(l)=l mod J. Para J≥L con δ grande, A es de rango columna pleno (identificable);
    δ→1/J ⇒ columnas casi uniformes ⇒ A casi singular (identificación débil).
    """
    if not (0.0 < delta <= 1.0):
        raise ValueError(f"delta debe estar en (0,1], se recibió {delta}")
    off = (1.0 - delta) / (J - 1) if J > 1 else 0.0
    A = np.full((J, L), off)
    for l in range(L):
        A[l % J, l] = delta
    return A


@dataclass
class MuestraAbstracta:
    m_hat: np.ndarray   # frecuencias observables (J,)
    A: np.ndarray       # mezcla oráculo (J,L)
    theta0: np.ndarray  # verdad latente (L,)
    obs: np.ndarray | None = None  # categoría observable por unidad (n,) — para CV de momentos


class DGPAbstracto:
    """θ0 ~ Dirichlet(α·1_L); observable m0 = A·θ0; conteos ~ Multinomial(n, m0)."""

    def __init__(self, L: int, J: int | None = None, delta: float = 0.7,
                 alpha_dgp: float = 1.0, dgp_seed: int = 0, theta0=None):
        self.L = L
        self.J = L if J is None else J
        self.delta = float(delta)
        if theta0 is None:
            rng = np.random.default_rng(dgp_seed)
            self.theta0 = rng.dirichlet(np.full(L, float(alpha_dgp)))
        else:                                  # θ0 fijo (DGP C/D/E)
            t = np.asarray(theta0, float)
            self.theta0 = t / t.sum()
        self.A = construir_mezcla_generica(L, self.J, delta)
        self.m0 = self.A @ self.theta0  # (J,), suma 1

    def muestrear(self, n: int, rng: np.random.Generator) -> MuestraAbstracta:
        obs = rng.choice(self.J, size=n, p=self.m0)
        conteos = np.bincount(obs, minlength=self.J)
        return MuestraAbstracta(m_hat=conteos.astype(float) / n, A=self.A,
                                theta0=self.theta0, obs=obs)
