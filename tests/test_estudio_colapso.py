"""Estudio de colapso riguroso (resultado central del paper)."""

import numpy as np

from estimadores_po.experimentos.estudio_colapso import (
    ajuste_loglog,
    correr_grilla,
    descomposicion_modos,
    residuos_estructura,
)
from estimadores_po.experimentos.estudio_colapso_real import correr_grilla_real


def test_ajuste_loglog_ley_de_potencia():
    x = np.array([1.0, 2, 4, 8, 16, 32, 64])
    pend, r2 = ajuste_loglog(x, 3.0 * x ** -1.0)
    assert abs(pend - (-1.0)) < 1e-6 and r2 > 0.9999


def test_rho_colapsa_mejor_y_pendiente_cercana_menos_uno():
    df = correr_grilla(Ks=[2, 3], ns=[1000, 4000, 16000], deltas=[0.5, 0.85], R=40, seed=0)
    p_rho, r2_rho = ajuste_loglog(df["sigmin*sqrt(Nmin)"].values, df["tv"].values)
    _, r2_n = ajuste_loglog(df["n (solo)"].values, df["tv"].values)
    assert r2_rho > r2_n                     # ρ̂ colapsa mejor que n solo
    assert r2_rho > 0.8
    assert abs(p_rho + 1.0) < 0.25           # pendiente ≈ −1 (ley RMSE·ρ̂≈cte)


def test_descomposicion_dos_modos():
    df = correr_grilla(Ks=[2, 3, 4], ns=[500, 2000, 8000, 20000], deltas=[0.4, 0.6, 0.85],
                       R=120, seed=0)
    d = descomposicion_modos(df, B=500)
    assert d["R2"] > 0.9                      # los dos modos explican casi todo
    assert abs(d["coef_Nmin"] + 0.5) < 0.15   # sparsity ≈ −0.5 (teoría)
    assert d["coef_sigmin"] < -0.7            # identificación fuerte (≤ −1 aprox)


def test_colapso_robusto_a_familia_de_dgp():
    # la ley vale también para θ0 estructurado (DGP C diagonal), no solo Dirichlet
    from estimadores_po.dgp.dgps_extra import theta0_diagonal
    df = correr_grilla(Ks=[2, 3], ns=[1000, 4000, 16000], deltas=[0.45, 0.85], R=60,
                       theta0_fn=lambda K: theta0_diagonal(K, 1.5))
    p, r2 = ajuste_loglog(df["sigmin*sqrt(Nmin)"].values, df["tv"].values)
    assert r2 > 0.8 and abs(p + 1.0) < 0.3


def test_residuos_refinado_menos_estructura():
    df = correr_grilla(Ks=[2, 3, 4], ns=[500, 2000, 8000, 20000], deltas=[0.4, 0.6, 0.85],
                       R=120, seed=0)
    simple = residuos_estructura(df, 1.0, 0.5)        # ρ̂ teórico
    refinado = residuos_estructura(df, 1.45, 0.5)     # exponente de identificación refinado
    assert refinado["r2_resid"] < simple["r2_resid"]  # el refinado quita estructura residual


def test_colapso_con_estimador_real():
    # con Â estimada (estimador real), ρ̂ sigue colapsando mejor que n solo
    df = correr_grilla_real(ns=[1000, 4000, 16000], deltas=[0.4, 0.7, 0.9], R=40)
    _, r2_rho = ajuste_loglog(df["sigmin*sqrt(n)"].values, df["tv"].values)
    _, r2_n = ajuste_loglog(df["n (solo)"].values, df["tv"].values)
    assert r2_rho > r2_n
    assert r2_rho > 0.6
