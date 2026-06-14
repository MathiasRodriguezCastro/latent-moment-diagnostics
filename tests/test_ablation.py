"""Experimento 8: ablation de regularización (§10.9)."""

import numpy as np

from estimadores_po.dgp.abstracto import DGPAbstracto
from estimadores_po.experimentos.experimento_ablation import correr_ablation, estrategias


def test_ablation_estructura_y_brecha_no_negativa():
    dgp = DGPAbstracto(L=9, delta=0.6, alpha_dgp=0.3, dgp_seed=7)
    c = np.zeros(9); c[:4] = 1.0
    df = correr_ablation(dgp, c, n=400, R=3, n_folds=3, seed=0)
    assert set(df["estrategia"]) == set(estrategias())
    assert np.all(np.isfinite(df["rmse_datadriven"]))
    # el oráculo elige por-réplica el mejor valor ⇒ nunca peor que la regla data-driven
    assert np.all(df["brecha"] >= -1e-9)
    assert "sin_reg (CLS)" in set(df["estrategia"])
