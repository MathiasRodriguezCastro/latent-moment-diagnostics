"""Recuperación con A oráculo a n grande y respeto del simplex."""

import numpy as np

from estimadores_po.core.mezcla import construir_A
from estimadores_po.dgp.dirichlet import DGPDirichlet
from estimadores_po.estimadores.auglag import EstimadorAugLag
from estimadores_po.estimadores.cls import EstimadorCLS
from estimadores_po.estimadores.plugin import EstimadorPlugin
from estimadores_po.momentos.binarios import momentos_incondicionales


def _muestra_grande(n=40000, seed=1):
    dgp = DGPDirichlet(J=4, delta=0.9, alpha_dgp=1.0, p=0.5, dgp_seed=3)
    A = construir_A(dgp.eta, p=dgp.p)
    rng = np.random.default_rng(seed)
    mu = dgp.muestrear(n, rng)
    m = momentos_incondicionales(mu.X, mu.Y, mu.C, dgp.J)
    return dgp.theta0, A, m


def test_cls_recupera_a_n_grande():
    theta0, A, m = _muestra_grande()
    res = EstimadorCLS(backend="cvxpy").fit(m, A)
    assert res.exito
    assert np.all(res.theta >= -1e-7)
    assert abs(res.theta.sum() - 1.0) < 1e-6
    # TV pequeña a n grande
    assert 0.5 * np.abs(res.theta - theta0).sum() < 0.03


def test_auglag_respeta_simplex():
    theta0, A, m = _muestra_grande()
    res = EstimadorAugLag().fit(m, A)
    assert np.all(res.theta >= -1e-7)
    assert abs(res.theta.sum() - 1.0) < 1e-6
    assert 0.5 * np.abs(res.theta - theta0).sum() < 0.05


def test_plugin_corre():
    _, A, m = _muestra_grande()
    res = EstimadorPlugin().fit(m, A)
    assert res.theta.size == 4
    assert np.isfinite(res.residuo_final)
