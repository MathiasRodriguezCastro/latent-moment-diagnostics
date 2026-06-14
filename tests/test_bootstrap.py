"""Bootstrap en M0: verificar que CORRE y reporta diagnósticos honestos.

NO se exige cobertura perfecta. Se chequea: intervalos finitos, robustez a celdas vacías,
reporte de tasa de fallos, y cobertura razonable en DGP denso lejos de la frontera.
"""

import numpy as np

from estimadores_po.core.funcionales import pns
from estimadores_po.core.mezcla import construir_A
from estimadores_po.dgp.dirichlet import DGPDirichlet
from estimadores_po.estimadores.cls import EstimadorCLS
from estimadores_po.experimentos.config import ConfigExperimento
from estimadores_po.experimentos.montecarlo import correr_config
from estimadores_po.inferencia.bootstrap import bootstrap_thetas, ci_percentil


def test_intervalo_finito():
    dgp = DGPDirichlet(J=3, delta=0.9, alpha_dgp=5.0, p=0.5, dgp_seed=4)
    A = construir_A(dgp.eta, p=dgp.p)
    rng = np.random.default_rng(0)
    mu = dgp.muestrear(2000, rng)
    thetas, n_fallos = bootstrap_thetas(mu, EstimadorCLS(), A, B=200, rng=rng)
    assert thetas.shape[0] >= 1
    assert np.all(np.isfinite(thetas))
    lo, hi = ci_percentil([pns().value(t) for t in thetas])
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi


def test_robusto_a_celdas_vacias():
    # n chico y J grande -> muchas celdas vacías; no debe romper
    dgp = DGPDirichlet(J=8, delta=0.9, alpha_dgp=0.2, p=0.5, dgp_seed=5)
    A = construir_A(dgp.eta, p=dgp.p)
    rng = np.random.default_rng(1)
    mu = dgp.muestrear(50, rng)
    thetas, n_fallos = bootstrap_thetas(mu, EstimadorCLS(), A, B=100, rng=rng)
    assert thetas.shape[0] >= 1
    assert np.all(np.isfinite(thetas))
    assert 0.0 <= (n_fallos / 100) <= 1.0


def test_cobertura_razonable_dgp_denso():
    # DGP denso (alpha grande), proxy fuerte -> lejos de la frontera
    cfg = ConfigExperimento(
        n=2000, J=3, delta=0.9, alpha_dgp=5.0, R=30, B=150, seed=11, dgp_seed=4
    )
    filas = correr_config(cfg, hacer_bootstrap=True)
    fila = next(f for f in filas
                if f["estimador"].startswith("cls") and f["funcional"] == "PNS")
    assert 0.5 <= fila["cobertura"] <= 1.0
    assert np.isfinite(fila["longitud_media_ci"])
    assert np.isfinite(fila["mc_se_cobertura"])
