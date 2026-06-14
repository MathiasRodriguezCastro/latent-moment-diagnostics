"""Estrategias de estabilización E5–E8, E11."""

import numpy as np
import pytest

from estimadores_po.dgp.abstracto import DGPAbstracto, construir_mezcla_generica
from estimadores_po.estimadores.regularizados import (
    EstimadorMaxEntropia,
    EstimadorPesosRobustos,
    EstimadorPooling,
    EstimadorRidge,
    EstimadorSmoothingDirichlet,
    EstimadorSuavidad,
    operador_diferencias,
)

THETA0 = np.array([0.4, 0.25, 0.2, 0.15])
A_FUERTE = construir_mezcla_generica(L=4, J=4, delta=0.9)
M_POB = A_FUERTE @ THETA0


def _valido(th):
    return np.all(th >= -1e-6) and abs(th.sum() - 1.0) < 1e-5


@pytest.mark.parametrize("est", [
    EstimadorRidge(lam=1e-5),
    EstimadorMaxEntropia(lam=1e-5),
    EstimadorSuavidad(lam=1e-5, K=2),
])
def test_recuperan_theta0_con_lambda_chico(est):
    th = est.fit(M_POB, A_FUERTE).theta
    assert _valido(th)
    assert np.allclose(th, THETA0, atol=2e-2)


def test_smoothing_y_pesos_validos():
    dgp = DGPAbstracto(L=4, delta=0.9, dgp_seed=1)
    mu = dgp.muestrear(3000, np.random.default_rng(0))
    for est in (EstimadorSmoothingDirichlet(alpha=0.5), EstimadorPesosRobustos()):
        th = est.fit(mu.m_hat, dgp.A, n=3000).theta
        assert _valido(th)
        assert 0.5 * np.abs(th - dgp.theta0).sum() < 0.05   # TV chica a n grande


def test_operador_diferencias_forma():
    D = operador_diferencias(2)
    assert D.shape == (4, 4)        # K=2: 4 aristas (2 horizontales + 2 verticales)
    assert np.allclose(D.sum(axis=1), 0.0)   # cada fila es una diferencia (suma 0)
    D3 = operador_diferencias(3)
    assert D3.shape == (12, 9)      # K=3: 6 horizontales + 6 verticales


def test_ridge_encoge_hacia_base():
    # con λ grande y base uniforme, θ̂ se acerca al uniforme
    th = EstimadorRidge(lam=1e3).fit(M_POB, A_FUERTE).theta
    assert np.allclose(th, 0.25, atol=0.05)


def test_pooling_valido_con_celdas_raras():
    # L=16, J=16, n chico -> muchas celdas raras que se agrupan
    dgp = DGPAbstracto(L=16, delta=0.85, alpha_dgp=0.3, dgp_seed=2)
    mu = dgp.muestrear(300, np.random.default_rng(0))
    th = EstimadorPooling(c_min=10).fit(mu.m_hat, dgp.A, n=300).theta
    assert _valido(th)
