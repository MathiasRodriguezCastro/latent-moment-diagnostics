"""DGP C/D/E (§6.3–6.5) y funcionales ordinales (§2.2)."""

import numpy as np

from estimadores_po.core.funcionales import funcionales_ordinales
from estimadores_po.dgp.abstracto import DGPAbstracto
from estimadores_po.dgp.dgps_extra import (
    theta0_continuo,
    theta0_diagonal,
    theta0_efecto_raro,
)
from estimadores_po.estimadores.cls import EstimadorCLS


def test_funcionales_ordinales_particionan():
    K = 4
    th = theta0_diagonal(K, gamma=1.0)
    fs = funcionales_ordinales(K)
    assert [f.name for f in fs] == ["P{Y1>Y0}", "P{Y1<Y0}", "P{Y1=Y0}"]
    assert abs(sum(f.value(th) for f in fs) - 1.0) < 1e-12   # particionan la masa


def test_dgp_C_diagonal():
    th = theta0_diagonal(4, gamma=2.0)
    assert abs(th.sum() - 1.0) < 1e-12
    # mucha más masa en la diagonal (a=b) que fuera
    peq = funcionales_ordinales(4)[2].value(th)        # P{Y1=Y0}
    assert peq > 0.5
    assert np.allclose(theta0_diagonal(4, gamma=0.0), 1 / 16)   # γ=0 ⇒ uniforme


def test_dgp_D_efecto_raro_calibrado():
    for eta in (0.01, 0.05, 0.10):
        th = theta0_efecto_raro(4, eta=eta)
        gt = funcionales_ordinales(4)[0].value(th)     # P{Y1>Y0}
        assert abs(gt - eta) < 1e-9


def test_dgp_E_continuo_valido():
    th = theta0_continuo(4, rho=0.6, seed=1)
    assert abs(th.sum() - 1.0) < 1e-9
    fs = funcionales_ordinales(4)
    assert abs(sum(f.value(th) for f in fs) - 1.0) < 1e-9


def test_recupera_funcional_ordinal_a_n_grande():
    th0 = theta0_diagonal(4, gamma=1.5)
    dgp = DGPAbstracto(L=16, delta=0.9, theta0=th0)
    mu = dgp.muestrear(40000, np.random.default_rng(0))
    th = EstimadorCLS(backend="slsqp").fit(mu.m_hat, dgp.A).theta
    f = funcionales_ordinales(4)[2]                    # P{Y1=Y0}
    assert abs(f.value(th) - f.value(th0)) < 0.03
