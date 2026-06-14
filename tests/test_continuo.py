"""Extensiones continuas: umbrales (outcome) y pares de dosis (tratamiento). §2.4–2.5, §10.6."""

import numpy as np

from estimadores_po.core.funcionales import funcionales_ordinales
from estimadores_po.dgp.abstracto import DGPAbstracto
from estimadores_po.dgp.continuo import (
    potenciales_continuos,
    tasa_celdas_vacias_binning,
    theta0_dosis_par,
    theta0_umbral,
)
from estimadores_po.estimadores.cls import EstimadorCLS


def test_umbral_da_binario_valido():
    Y0, Y1 = potenciales_continuos(50000, rho=0.6, seed=0)
    th = theta0_umbral(Y0, Y1, tau0=np.median(Y0), tau1=np.median(Y1))
    assert th.shape == (4,) and abs(th.sum() - 1.0) < 1e-9
    assert np.all(th >= 0)


def test_dosis_par_valido():
    th = theta0_dosis_par(x_r=0.2, x_s=0.8, K=4, seed=1)
    assert th.shape == (16,) and abs(th.sum() - 1.0) < 1e-9


def test_cuantiles_reducen_celdas_vacias():
    Y0, Y1 = potenciales_continuos(100000, rho=0.5, seed=2)
    vac_cuant = tasa_celdas_vacias_binning(Y0, Y1, K=5, modo="cuantiles", n_sub=300)
    vac_unif = tasa_celdas_vacias_binning(Y0, Y1, K=5, modo="uniforme", n_sub=300)
    assert vac_cuant <= vac_unif          # cuantiles reparten masa ⇒ menos celdas vacías


def test_estimar_funcional_en_dosis_par():
    th0 = theta0_dosis_par(x_r=0.3, x_s=0.7, K=3, seed=3)
    dgp = DGPAbstracto(L=9, delta=0.9, theta0=th0)
    mu = dgp.muestrear(40000, np.random.default_rng(0))
    th = EstimadorCLS(backend="slsqp").fit(mu.m_hat, dgp.A).theta
    f = funcionales_ordinales(3)[2]       # P{iguales}
    assert abs(f.value(th) - f.value(th0)) < 0.04
