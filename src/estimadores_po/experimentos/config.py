"""Configuración de un experimento Monte Carlo (reproducible)."""

from __future__ import annotations

from dataclasses import dataclass, asdict

from .. import __version__


@dataclass(frozen=True)
class ConfigExperimento:
    n: int                       # tamaño muestral
    J: int                       # categorías del proxy
    delta: float                 # fuerza del proxy (identificación)
    alpha_dgp: float             # concentración Dirichlet del DGP (sparsity de tipos)
    K: int = 2                   # categorías del outcome (M0: binario)
    p: float = 0.5               # P(X=1), tratamiento aleatorizado
    R: int = 500                 # réplicas Monte Carlo
    B: int = 199                 # remuestreos bootstrap
    seed: int = 12345            # semilla global (réplicas derivan de ella)
    dgp_seed: int = 0            # semilla que fija θ0 (constante entre réplicas)
    alpha_ci: float = 0.05       # nivel de los intervalos
    estratificado: bool = False  # bootstrap estratificado por X
    overlap: float | None = None  # FUTURO: solo tiene efecto con IPW/estratificación; no usado en M0

    version: str = __version__

    def nombre(self) -> str:
        return (
            f"n{self.n}_K{self.K}_J{self.J}_d{self.delta}"
            f"_a{self.alpha_dgp}_seed{self.seed}"
        )

    def como_dict(self) -> dict:
        return asdict(self)
