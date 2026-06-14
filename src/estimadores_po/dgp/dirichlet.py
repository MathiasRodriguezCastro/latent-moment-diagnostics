"""DGP A (denso) y DGP B (sparse): θ0 ~ Dirichlet(α·1_L).

α grande (1, 5) -> tipos densos (DGP A). α chico (0.05, 0.1, 0.2) -> sparse (DGP B).
θ0 se genera UNA vez (con dgp_seed) y queda fijo para todas las R réplicas de la config;
las réplicas remuestrean datos del mismo θ0. El proxy η = P(C|T) lo fija (J, delta).
"""

from __future__ import annotations

import numpy as np

from ..core.mezcla import construir_eta
from ..core.simplex import muestrear_dirichlet
from ..core.tipos import L_BINARIO
from .base import DGPBase


class DGPDirichlet(DGPBase):
    def __init__(
        self,
        J: int,
        delta: float,
        alpha_dgp: float,
        p: float = 0.5,
        dgp_seed: int = 0,
        L: int = L_BINARIO,
    ):
        rng_dgp = np.random.default_rng(dgp_seed)
        theta0 = muestrear_dirichlet(rng_dgp, alpha_dgp, L)
        eta = construir_eta(J, delta, L)
        super().__init__(theta0=theta0, eta=eta, p=p)
        self.alpha_dgp = float(alpha_dgp)
        self.delta = float(delta)
        self.dgp_seed = int(dgp_seed)
