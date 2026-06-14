"""Replicación del estimador Shingaki–Kuroki (2021), Caso 2.

Validado contra el paper:
  - Tabla 1 (p(U) uniforme): p(u2)=PNS=0.25, p(u2)−p(u3)=0  ->  Tabla 2.
  - Tabla C.1 (p(U)=(5/16,5/16,5/16,1/16)): p(u2)=5/16=0.3125, p(u2)−p(u3)=0  ->  Tabla C.2.
Se chequea consistencia (media→verdad), recuperación válida en el simplex y exactitud a
nivel poblacional. Tolerancias generosas para no ser flaky.
"""

import numpy as np

from estimadores_po.core.funcionales import pns
from estimadores_po.dgp.shingaki2021 import THETA0_PAPER, DGPShingaki2021
from estimadores_po.estimadores.paper.shingaki2021 import EstimadorShingaki2021

P_U_C1 = [5 / 16, 5 / 16, 5 / 16, 1 / 16]  # Tabla C.1 (desbalanceado)


def _correr(n, R, p_U=None, seed=0):
    dgp = DGPShingaki2021(p_U=p_U)
    est = EstimadorShingaki2021()
    rng = np.random.default_rng(seed)
    thetas = []
    for _ in range(R):
        mu = dgp.muestrear(n, rng)
        thetas.append(est.estimar(mu.X, mu.Y, mu.Z, mu.W).theta)
    return np.array(thetas)


def test_recupera_pns_tabla1():
    th = _correr(n=2000, R=120, seed=1)             # verdad p(u2)=0.25
    assert abs(th[:, 1].mean() - 0.25) < 0.03
    assert abs((th[:, 1] - th[:, 2]).mean()) < 0.04  # p(u2)-p(u3) ≈ 0


def test_recupera_pns_tabla_c1():
    th = _correr(n=2000, R=120, p_U=P_U_C1, seed=2)  # verdad p(u2)=5/16=0.3125
    assert abs(th[:, 1].mean() - 5 / 16) < 0.03
    assert abs((th[:, 1] - th[:, 2]).mean()) < 0.04


def test_respeta_simplex_y_funcional():
    th = _correr(n=1000, R=30, seed=3)
    for t in th:
        assert np.all(t >= -1e-9)
        assert abs(t.sum() - 1.0) < 1e-6
    # el funcional PNS lee directamente p(u2) en el orden (π11,π10,π01,π00)
    assert pns().value(th[0]) == th[0][1]


def test_exacto_en_poblacion():
    # con n enorme, û recupera θ0 (verdad de la Tabla 1)
    th = _correr(n=200_000, R=1, seed=4)[0]
    assert np.allclose(th, 0.25, atol=0.02)


def test_sesgo_decrece_con_n():
    th_chico = _correr(n=300, R=120, seed=5)
    th_grande = _correr(n=5000, R=120, seed=5)
    rmse_chico = np.sqrt(np.mean((th_chico[:, 1] - 0.25) ** 2))
    rmse_grande = np.sqrt(np.mean((th_grande[:, 1] - 0.25) ** 2))
    assert rmse_grande < rmse_chico


def test_theta0_paper_es_uniforme():
    assert np.allclose(THETA0_PAPER, 0.25)
