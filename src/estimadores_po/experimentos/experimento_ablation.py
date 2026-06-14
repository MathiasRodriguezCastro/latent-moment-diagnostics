"""Experimento 8 (§10.9): ablation de regularización con selección data-driven.

Compara sin-regularización (CLS) contra cada estabilización, eligiendo el hiperparámetro por
CV de momentos (no por oráculo). Se reporta, por estrategia: RMSE del funcional con selección
data-driven, RMSE con selección oráculo, y la BRECHA (data-driven − oráculo). Reportar solo el
óptimo-oráculo es injusto contra el baseline y no transfiere a la práctica (§4.9).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..dgp.abstracto import DGPAbstracto
from ..estimadores.cls import EstimadorCLS
from ..estimadores.regularizados import (
    EstimadorMaxEntropia,
    EstimadorPesosRobustos,
    EstimadorPooling,
    EstimadorRidge,
    EstimadorSmoothingDirichlet,
)
from .seleccion import cv_momentos, error_funcional


def estrategias():
    """nombre -> (constructor(v), valores). El constructor ignora v si es baseline."""
    return {
        "sin_reg (CLS)": (lambda v: EstimadorCLS(backend="slsqp"), [0]),
        "E6 ridge": (lambda v: EstimadorRidge(lam=v), [0, 1e-4, 1e-3, 1e-2, 1e-1]),
        "E7 maxent": (lambda v: EstimadorMaxEntropia(lam=v), [1e-5, 1e-4, 1e-3, 1e-2]),
        "E5 smoothing": (lambda v: EstimadorSmoothingDirichlet(alpha=v), [0.1, 0.5, 1.0, 2.0]),
        "E9 pooling": (lambda v: EstimadorPooling(c_min=v), [1, 5, 10, 20]),
        "E11 pesos": (lambda v: EstimadorPesosRobustos(w_max=v), [1e2, 1e3, 1e4]),
    }


def correr_ablation(dgp, c, n, R, n_folds=4, seed=0):
    estr = estrategias()
    rng = np.random.default_rng(seed)
    acc = {k: {"dd": [], "or": []} for k in estr}
    for _ in range(R):
        mu = dgp.muestrear(n, rng)
        for k, (ctor, vals) in estr.items():
            # data-driven: CV de momentos
            v_cv, _ = cv_momentos(mu.obs, dgp.A, ctor, vals, n_folds, rng)
            th_dd = ctor(v_cv).fit(mu.m_hat, dgp.A, n=n).theta
            acc[k]["dd"].append(error_funcional(th_dd, mu.theta0, c))
            # oráculo: el valor que minimiza el error del funcional
            errs = [error_funcional(ctor(v).fit(mu.m_hat, dgp.A, n=n).theta, mu.theta0, c)
                    for v in vals]
            acc[k]["or"].append(min(errs))
    filas = []
    for k, d in acc.items():
        dd = np.sqrt(np.mean(np.square(d["dd"])))
        orr = np.sqrt(np.mean(np.square(d["or"])))
        filas.append({"estrategia": k, "rmse_datadriven": dd, "rmse_oraculo": orr,
                      "brecha": dd - orr})
    return pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Experimento 8: ablation de regularización.")
    ap.add_argument("--R", type=int, default=60)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    # DGP sparse (regularización debería ayudar): Dirichlet concentrado, proxy moderado
    dgp = DGPAbstracto(L=9, delta=0.6, alpha_dgp=0.3, dgp_seed=7)
    c = np.zeros(9); c[:4] = 1.0
    df = correr_ablation(dgp, c, args.n, args.R, seed=args.seed)
    df = df.sort_values("rmse_datadriven")
    print(f"Ablation (DGP sparse, n={args.n}, R={args.R}) — RMSE del funcional 'masa 1ª mitad':")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    base = df[df["estrategia"].str.startswith("sin_reg")]["rmse_datadriven"].iloc[0]
    print(f"\nbaseline sin_reg = {base:.4f}; estrategias por debajo MEJORAN con tuning data-driven.")
    return df


if __name__ == "__main__":
    main()
