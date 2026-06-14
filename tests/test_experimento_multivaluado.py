"""Generalización de ρ̂ a L=K² tipos (problema de momentos abstracto)."""

import numpy as np
import pandas as pd

from estimadores_po.dgp.abstracto import DGPAbstracto, construir_mezcla_generica
from estimadores_po.experimentos.experimento_multivaluado import correr_sweep
from estimadores_po.experimentos.experimento_proxy import r2_loglog


def test_mezcla_generica_columna_estocastica():
    A = construir_mezcla_generica(L=9, J=9, delta=0.8)
    assert A.shape == (9, 9)
    assert np.allclose(A.sum(axis=0), 1.0)        # columnas suman 1
    assert np.allclose(np.diag(A), 0.8)            # J=L ⇒ diagonal = delta


def test_dgp_abstracto_observable_valido():
    dgp = DGPAbstracto(L=16, delta=0.7, dgp_seed=4)
    assert abs(dgp.m0.sum() - 1.0) < 1e-12
    mu = dgp.muestrear(5000, np.random.default_rng(0))
    assert abs(mu.m_hat.sum() - 1.0) < 1e-9
    assert abs(dgp.theta0.sum() - 1.0) < 1e-12


def test_rho_colapsa_a_traves_de_K():
    df = pd.DataFrame(correr_sweep(Ks=[2, 3, 4], ns=[1000, 8000], deltas=[0.5, 0.85], R=80, seed=1))
    r2_rho = r2_loglog(df["rho"], df["tv_media"])
    assert r2_rho > r2_loglog(df["K"], df["tv_media"])   # mejor que K solo
    assert r2_rho > r2_loglog(df["n"], df["tv_media"])   # mejor que n solo
    assert r2_rho > 0.7
