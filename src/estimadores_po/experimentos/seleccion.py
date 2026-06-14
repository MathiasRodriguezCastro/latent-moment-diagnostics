"""Selección data-driven de hiperparámetros (§4.9): sin oráculo de θ0.

En la práctica no se conoce θ0, así que el hiperparámetro (α, λ, c_min, …) no puede elegirse
por MSE-oráculo. Se evalúa el PIPELINE COMPLETO incluyendo la regla de selección:

  - cv_momentos: validación cruzada sobre el AJUSTE DE MOMENTOS (held-out de momentos). Para
    cada valor, se ajusta θ̂ en folds de entrenamiento y se mide ‖A θ̂ − m̂_test‖² en el fold
    retenido; gana el valor de menor residuo de momentos held-out.
  - brecha_oraculo: compara el error sobre un funcional con selección ORÁCULO (conoce θ0) vs
    con selección data-driven; reportar solo el óptimo-oráculo es injusto y no transfiere.
"""

from __future__ import annotations

import numpy as np


def _m_de(obs, J, idx):
    return np.bincount(obs[idx], minlength=J).astype(float) / max(len(idx), 1)


def cv_momentos(obs, A, constructor, valores, n_folds: int = 5, rng=None):
    """Devuelve (valor_elegido, residuos_medios) por CV de ajuste de momentos held-out."""
    obs = np.asarray(obs)
    J = A.shape[0]
    rng = rng or np.random.default_rng(0)
    idx = rng.permutation(len(obs))
    folds = np.array_split(idx, n_folds)
    res = {}
    for v in valores:
        errs = []
        for k in range(n_folds):
            test = folds[k]
            train = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            m_tr, m_te = _m_de(obs, J, train), _m_de(obs, J, test)
            th = constructor(v).fit(m_tr, A, n=len(train)).theta
            errs.append(float(np.sum((A @ th - m_te) ** 2)))
        res[v] = float(np.mean(errs))
    v_best = min(res, key=res.get)
    return v_best, res


def error_funcional(theta, theta0, c) -> float:
    c = np.asarray(c, float)
    return abs(float(c @ theta) - float(c @ theta0))


def brecha_oraculo(muestra, constructor, valores, c, n_folds: int = 5, rng=None):
    """Brecha entre selección oráculo (conoce θ0) y data-driven (CV de momentos).

    Devuelve dict con el valor y el error |c·θ̂−c·θ0| de cada regla, y la brecha.
    """
    A, m, th0, obs = muestra.A, muestra.m_hat, muestra.theta0, muestra.obs
    n = len(obs)
    err_por_v = {}
    for v in valores:
        th = constructor(v).fit(m, A, n=n).theta
        err_por_v[v] = error_funcional(th, th0, c)
    v_oraculo = min(err_por_v, key=err_por_v.get)
    v_cv, _ = cv_momentos(obs, A, constructor, valores, n_folds, rng)
    return {
        "v_oraculo": v_oraculo, "err_oraculo": err_por_v[v_oraculo],
        "v_cv": v_cv, "err_cv": err_por_v[v_cv],
        "brecha": err_por_v[v_cv] - err_por_v[v_oraculo],
    }
