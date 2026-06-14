"""Bounds del conjunto identificado (§9) e Imbens–Manski (C3 iii) — fallback de la regla C2."""

import numpy as np

from estimadores_po.diagnostico.bounds import (
    bounds_funcional,
    bounds_lp,
    ci_imbens_manski,
    eps_honesto,
)
from estimadores_po.dgp.abstracto import DGPAbstracto


def test_eps_positivo_y_decrece_con_n():
    m = np.array([0.25, 0.25, 0.25, 0.25])
    assert eps_honesto(m, 1000) > 0
    assert eps_honesto(m, 20000) < eps_honesto(m, 1000)


def test_bounds_exactos_con_A_identidad_sin_ruido():
    # A=I, m=θ0, ε=0 ⇒ el único θ factible es θ0 ⇒ bounds colapsan al valor verdadero
    theta0 = np.array([0.5, 0.2, 0.2, 0.1])
    A = np.eye(4)
    c = np.array([1.0, 1.0, 0.0, 0.0])
    lo, hi = bounds_lp(A, theta0, c, eps=0.0)
    assert abs(lo - 0.7) < 1e-6 and abs(hi - 0.7) < 1e-6


def test_bounds_contienen_la_verdad():
    dgp = DGPAbstracto(L=9, delta=0.7, dgp_seed=3)
    c = np.zeros(9); c[:4] = 1.0
    psi0 = float(c @ dgp.theta0)
    mu = dgp.muestrear(20000, np.random.default_rng(0))
    lo, hi = bounds_funcional(dgp.A, mu.m_hat, c, 20000)
    assert lo <= psi0 <= hi


def test_bounds_mas_angostos_con_mas_datos():
    dgp = DGPAbstracto(L=9, delta=0.6, dgp_seed=1)
    c = np.zeros(9); c[:4] = 1.0
    rng = np.random.default_rng(2)
    lo1, hi1 = bounds_funcional(dgp.A, dgp.muestrear(1000, rng).m_hat, c, 1000)
    lo2, hi2 = bounds_funcional(dgp.A, dgp.muestrear(40000, rng).m_hat, c, 40000)
    assert (hi2 - lo2) < (hi1 - lo1)


def test_imbens_manski_mas_ajustado_que_bounds_conservadores():
    dgp = DGPAbstracto(L=9, delta=0.85, dgp_seed=3)
    c = np.zeros(9); c[:4] = 1.0
    rng = np.random.default_rng(0)
    mu = dgp.muestrear(4000, rng)
    lo, hi = ci_imbens_manski(dgp.A, mu.m_hat, c, 4000, B=80, rng=rng)
    blo, bhi = bounds_funcional(dgp.A, mu.m_hat, c, 4000)
    assert 0.0 <= lo <= hi <= 1.0
    assert (hi - lo) < (bhi - blo)          # IM tightenea el intervalo identificado


def test_imbens_manski_cobertura_razonable():
    dgp = DGPAbstracto(L=9, delta=0.8, dgp_seed=3)
    c = np.zeros(9); c[:4] = 1.0
    psi0 = float(c @ dgp.theta0)
    rng = np.random.default_rng(7)
    cubre = []
    for _ in range(20):
        mu = dgp.muestrear(4000, rng)
        lo, hi = ci_imbens_manski(dgp.A, mu.m_hat, c, 4000, B=30, rng=rng)
        cubre.append(lo <= psi0 <= hi)
    assert np.mean(cubre) >= 0.75           # IM ~0.9; cota laxa para no ser flaky
