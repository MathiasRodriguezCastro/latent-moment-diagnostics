"""Separación de los dos modos de falla con el estimador titular (Experimento 3).

Lock del señal central: a igual n, un proxy DÉBIL (δ chico) da peor RMSE(PNS) y peor
condición de P̂x que un proxy FUERTE; y la condición empeora con δ (identificación), no se
arregla con n.
"""

import numpy as np
import pandas as pd

from estimadores_po.dgp.shingaki2021 import DGPShingaki2021
from estimadores_po.estimadores.paper.shingaki2021 import condicion_Px, rho_caso2
from estimadores_po.experimentos.experimento_proxy import (
    analisis_colapso,
    correr_sweep,
    r2_loglog,
)


def test_proxy_debil_peor_que_fuerte():
    filas = correr_sweep(ns=[2000], deltas=[0.3, 0.9], R=60, seed=1)
    debil = next(f for f in filas if f["delta"] == 0.3)
    fuerte = next(f for f in filas if f["delta"] == 0.9)
    assert debil["rmse_PNS"] > fuerte["rmse_PNS"]            # identificación débil duele
    assert debil["kappa_Px_mediana"] > fuerte["kappa_Px_mediana"]


def test_condicion_finita_con_proxy_fuerte():
    dgp = DGPShingaki2021(delta=0.9)
    mu = dgp.muestrear(5000, np.random.default_rng(0))
    k1, k0 = condicion_Px(mu.X, mu.Y, mu.Z, mu.W)
    assert np.isfinite(k1) and np.isfinite(k0)
    assert k1 < 1e4 and k0 < 1e4


def test_dgp_delta_por_defecto_reproduce_tabla1():
    # delta=0.7 debe dar el proxy 7/10 de la Tabla 1
    dgp = DGPShingaki2021()
    assert np.allclose(np.diag(dgp.pZ), 0.7)
    assert np.allclose(dgp.pZ[0], [0.7, 0.1, 0.1, 0.1])


def test_rho_caso2_proxy_fuerte_mas_estable():
    rng = np.random.default_rng(0)
    d_fuerte = rho_caso2(*_obs(DGPShingaki2021(delta=0.9).muestrear(4000, rng)))
    d_debil = rho_caso2(*_obs(DGPShingaki2021(delta=0.3).muestrear(4000, rng)))
    assert d_fuerte["valido"] and d_debil["valido"]
    # ρ̂ (σ_min·√n_x) mayor con proxy fuerte (más estable); κ menor
    assert d_fuerte["rho_sig_sqrtnx"] > d_debil["rho_sig_sqrtnx"]
    assert d_fuerte["kappa_Px"] < d_debil["kappa_Px"]


def test_r2_loglog_detecta_ley_de_potencia():
    x = np.array([1.0, 2, 4, 8, 16, 32])
    assert r2_loglog(x, 3.0 * x ** -0.5) > 0.999      # ley de potencia exacta
    # y con varianza pero no monótona en x: el ajuste log-log explica poco
    assert r2_loglog(x, np.array([2.0, 1, 2, 1, 2, 1])) < 0.5


def test_rho_colapsa_mejor_que_n_solo():
    df = pd.DataFrame(correr_sweep(ns=[500, 4000], deltas=[0.3, 0.6, 0.9], R=100, seed=2))
    col = analisis_colapso(df).set_index("predictor")["R2_loglog"]
    mejor_rho = max(col[k] for k in
                    ["rho_sig_sqrtnx", "rho_sqrtnx_over_k", "rho_sig_sqrtcell", "rho_sqrtcell_over_k"])
    assert mejor_rho > col["n (solo)"]   # el escalar combinado colapsa mejor que n solo


def _obs(mu):
    return mu.X, mu.Y, mu.Z, mu.W
