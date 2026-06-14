"""C2: regla diagnóstica accionable sobre ρ̂."""

import numpy as np

from estimadores_po.dgp.shingaki2021 import DGPShingaki2021
from estimadores_po.experimentos.diagnostico_c2 import (
    auc,
    correr_pool,
    diagnosticar,
    mejor_umbral,
    validar_heldout,
)


def test_auc_casos_extremos():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1.0   # separación perfecta
    assert auc([4, 3, 2, 1], [False, False, True, True]) == 0.0   # invertido
    assert abs(auc([1, 2, 3, 4], [True, False, False, True]) - 0.5) < 1e-9


def test_mejor_umbral_separa():
    c, j = mejor_umbral([0.1, 0.2, 0.3, 0.4], [False, False, True, True])
    assert 0.2 < c < 0.3 and j == 1.0


def test_diagnosticar_fuerte_vs_debil():
    rng = np.random.default_rng(0)
    fuerte = DGPShingaki2021(delta=0.9).muestrear(8000, rng)
    debil = DGPShingaki2021(delta=0.3).muestrear(400, rng)
    c = 0.25
    df = diagnosticar(fuerte.X, fuerte.Y, fuerte.Z, fuerte.W, c)
    dd = diagnosticar(debil.X, debil.Y, debil.Z, debil.W, c)
    assert df["confiable"] is True
    assert dd["confiable"] is False
    assert "PNS" in df["veredicto"] and "retroceder" in dd["veredicto"]


def test_rho_clasifica_mejor_que_n_y_generaliza():
    df = correr_pool(ns=[500, 5000], deltas=[0.3, 0.6, 0.9], R=120, seed=1)
    df["confiable"] = df["abs_err"] <= 0.07
    assert auc(df["rho"], df["confiable"]) > auc(df["n"], df["confiable"])
    ho = validar_heldout(df, tau=0.07)
    assert ho["accuracy_heldout_media"] > 0.7   # la regla generaliza a configs retenidas
