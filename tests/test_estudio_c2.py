"""Evaluación rigurosa de la regla C2 (paper)."""

import numpy as np

from estimadores_po.experimentos.estudio_c2 import (
    auc_bootstrap,
    correr_pool,
    heldout_por_config,
    punto_de_ruptura,
)


def test_auc_bootstrap_ordenado():
    score = np.array([1.0, 2, 3, 4, 5, 6])
    label = np.array([False, False, False, True, True, True])
    a, lo, hi = auc_bootstrap(score, label, B=300)
    assert lo <= a <= hi and a > 0.9


def test_rho_mejor_predictor_y_heldout():
    df = correr_pool([2, 3, 4], [800, 4000], [0.45, 0.85], R=60, tau=0.05, seed=1)
    a_rho = auc_bootstrap(df["rho"], df["confiable"])[0]
    a_n = auc_bootstrap(df["n"], df["confiable"])[0]
    assert a_rho > a_n                       # ρ̂ predice mejor que n
    ho, ncfg = heldout_por_config(df)
    assert ho > 0.7 and ncfg >= 4            # la regla generaliza held-out


def test_punto_de_ruptura_recupera_umbral():
    rng = np.random.default_rng(0)
    rho = np.exp(rng.uniform(-0.5, 4, 3000))
    p = 1.0 / (1.0 + np.exp(-(np.log(rho) - np.log(5.0)) * 3))   # transición en ρ=5
    conf = (rng.random(3000) < p).astype(int)
    r = punto_de_ruptura(rho, conf, B=120)
    assert 4.0 < r["rho_star"] < 6.5         # recupera el umbral verdadero (~5)
    assert r["pendiente"] > 1.0              # transición abrupta
