"""Funcionales como objetos/callables: el estimando titular es ψ = f(θ), no θ crudo.

PNS es lineal (ψ = c·θ); PN y PS son RATIOS, no lineales. Por eso se modelan como una
jerarquía de objetos con .value(theta), no como simples vectores c.

Convención binaria usual (θ = (π11, π10, π01, π00)):
    PNS = π10
    PN  = π10 / (π10 + π11)      (= P{Y(0)=0 | Y(1)=1})
    PS  = π10 / (π10 + π00)      (= P{Y(1)=1 | Y(0)=0})
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .tipos import IDX_PI00, IDX_PI10, IDX_PI11, L_BINARIO


class Functional:
    """Funcional ψ = f(θ). Subclasear y sobreescribir value()."""

    def __init__(self, name: str):
        self.name = name

    def value(self, theta: np.ndarray) -> float:
        raise NotImplementedError

    def __call__(self, theta: np.ndarray) -> float:
        return self.value(theta)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class LinearFunctional(Functional):
    """ψ = c·θ con c fijo (no se diluye con K, a diferencia del error por celda)."""

    def __init__(self, name: str, c: Sequence[float]):
        super().__init__(name)
        self.c = np.asarray(c, dtype=float)

    def value(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        return float(self.c @ theta)


class RatioFunctional(Functional):
    """ψ = (Σ_{i∈num} θ_i) / (Σ_{i∈den} θ_i). Denominador ~0 se maneja con eps."""

    def __init__(
        self,
        name: str,
        num_idx: Sequence[int],
        den_idx: Sequence[int],
        eps: float = 1e-12,
    ):
        super().__init__(name)
        self.num_idx = list(num_idx)
        self.den_idx = list(den_idx)
        self.eps = eps

    def value(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        num = float(theta[self.num_idx].sum())
        den = float(theta[self.den_idx].sum())
        return num / (den + self.eps)


def _e(idx: int, L: int = L_BINARIO) -> np.ndarray:
    v = np.zeros(L)
    v[idx] = 1.0
    return v


def pns() -> LinearFunctional:
    return LinearFunctional("PNS", _e(IDX_PI10))


def pn() -> RatioFunctional:
    return RatioFunctional("PN", num_idx=[IDX_PI10], den_idx=[IDX_PI10, IDX_PI11])


def ps() -> RatioFunctional:
    return RatioFunctional("PS", num_idx=[IDX_PI10], den_idx=[IDX_PI10, IDX_PI00])


def funcionales_binarios() -> list[Functional]:
    """Los tres funcionales titulares del caso binario."""
    return [pns(), pn(), ps()]


def funcionales_ordinales(K: int) -> list[Functional]:
    """Funcionales del caso multivaluado/ordinal sobre tipos (a,b)=(Y(1),Y(0)), índice a*K+b:
    P{Y(1)>Y(0)}, P{Y(1)<Y(0)}, P{Y(1)=Y(0)}. Con c fijo NO se diluyen con K (§2.2)."""
    def c_de(pred):
        return np.array([1.0 if pred(a, b) else 0.0 for a in range(K) for b in range(K)])
    return [
        LinearFunctional("P{Y1>Y0}", c_de(lambda a, b: a > b)),
        LinearFunctional("P{Y1<Y0}", c_de(lambda a, b: a < b)),
        LinearFunctional("P{Y1=Y0}", c_de(lambda a, b: a == b)),
    ]
