"""Selección data-driven de hiperparámetros (§4.9)."""

import numpy as np

from estimadores_po.dgp.abstracto import DGPAbstracto
from estimadores_po.estimadores.regularizados import EstimadorRidge
from estimadores_po.experimentos.seleccion import brecha_oraculo, cv_momentos

LAMBDAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]


def _constructor(l):
    return EstimadorRidge(lam=l)


def test_cv_elige_valor_de_la_lista():
    dgp = DGPAbstracto(L=9, delta=0.6, alpha_dgp=0.5, dgp_seed=1)
    mu = dgp.muestrear(800, np.random.default_rng(0))
    v, res = cv_momentos(mu.obs, dgp.A, _constructor, LAMBDAS, n_folds=4,
                         rng=np.random.default_rng(1))
    assert v in LAMBDAS
    assert all(np.isfinite(list(res.values())))


def test_brecha_oraculo_no_negativa():
    dgp = DGPAbstracto(L=9, delta=0.55, alpha_dgp=0.3, dgp_seed=2)
    mu = dgp.muestrear(800, np.random.default_rng(3))
    c = np.zeros(9); c[:4] = 1.0
    out = brecha_oraculo(mu, _constructor, LAMBDAS, c, n_folds=4,
                         rng=np.random.default_rng(4))
    # el oráculo minimiza el error del funcional ⇒ la regla data-driven no puede ser mejor
    assert out["brecha"] >= -1e-9
    assert out["v_oraculo"] in LAMBDAS and out["v_cv"] in LAMBDAS
