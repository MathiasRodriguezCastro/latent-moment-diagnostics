"""El RMSE de un funcional baja con n (con tolerancia, NO monotonía estricta)."""

import numpy as np

from estimadores_po.experimentos.config import ConfigExperimento
from estimadores_po.experimentos.montecarlo import correr_config


def _rmse_pns_cls(n, R=40):
    cfg = ConfigExperimento(
        n=n, J=4, delta=0.9, alpha_dgp=1.0, R=R, B=0, seed=7, dgp_seed=2
    )
    filas = correr_config(cfg, hacer_bootstrap=False)
    for f in filas:
        if f["estimador"].startswith("cls") and f["funcional"] == "PNS":
            return f["rmse"]
    raise AssertionError("no se encontró la fila CLS/PNS")


def test_rmse_decrece_con_n():
    rmse_chico = _rmse_pns_cls(500)
    rmse_grande = _rmse_pns_cls(10000)
    # con 20x más datos el RMSE debe caer claramente; tolerancia generosa
    assert rmse_grande < rmse_chico
    assert rmse_grande < 0.5 * rmse_chico + 1e-3


def test_columnas_clave_presentes():
    cfg = ConfigExperimento(n=1000, J=4, delta=0.9, alpha_dgp=1.0, R=10, B=0, seed=1)
    fila = correr_config(cfg, hacer_bootstrap=False)[0]
    for col in ("kappa", "rho_sqrtNmin_sigmin", "N_min", "version",
                "mc_se_bias", "tv_media", "tasa_convergencia"):
        assert col in fila
