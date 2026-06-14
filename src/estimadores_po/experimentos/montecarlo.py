"""Harness Monte Carlo: para una configuración, corre R réplicas, aplica los estimadores,
agrega métricas y devuelve filas (formato largo: una por estimador × funcional) listas para CSV.

Reproducibilidad: las semillas de cada réplica (y de su bootstrap) se DERIVAN de la semilla
global vía SeedSequence.spawn, de modo que la corrida es determinística y reanudable.
"""

from __future__ import annotations

import numpy as np

from ..core.funcionales import funcionales_binarios
from ..core.mezcla import construir_A, diagnosticos_mezcla
from ..dgp.dirichlet import DGPDirichlet
from ..diagnostico.rho import columnas_rho
from ..estimadores.auglag import EstimadorAugLag
from ..estimadores.cls import EstimadorCLS
from ..estimadores.plugin import EstimadorPlugin
from ..inferencia.bootstrap import bootstrap_thetas, ci_percentil
from ..metricas import metricas as M
from ..momentos.binarios import momentos_incondicionales
from .config import ConfigExperimento


def estimadores_por_defecto():
    return [EstimadorPlugin(), EstimadorCLS(backend="cvxpy"), EstimadorAugLag()]


def correr_config(
    cfg: ConfigExperimento,
    estimadores=None,
    funcionales=None,
    hacer_bootstrap: bool = True,
    bootstrap_backend: str = "slsqp",
) -> list[dict]:
    if estimadores is None:
        estimadores = estimadores_por_defecto()
    if funcionales is None:
        funcionales = funcionales_binarios()

    dgp = DGPDirichlet(
        J=cfg.J, delta=cfg.delta, alpha_dgp=cfg.alpha_dgp, p=cfg.p, dgp_seed=cfg.dgp_seed
    )
    theta0 = dgp.theta0
    A = construir_A(dgp.eta, p=cfg.p)
    diag = diagnosticos_mezcla(A)
    psi0 = {f.name: f.value(theta0) for f in funcionales}

    # estimador para el bootstrap: el primer CLS si lo hay
    idx_boot = next((j for j, e in enumerate(estimadores)
                     if e.nombre.startswith("cls")), None)

    # acumuladores
    nE = len(estimadores)
    psis = [{f.name: [] for f in funcionales} for _ in range(nE)]
    exitos = [[] for _ in range(nE)]
    residuos = [[] for _ in range(nE)]
    viol = [[] for _ in range(nE)]
    front = [[] for _ in range(nE)]
    tvs = [[] for _ in range(nE)]
    solvers = ["" for _ in range(nE)]
    cis = {f.name: [] for f in funcionales}
    tasa_fallos_boot = []
    rho_acc = []

    ss = np.random.SeedSequence(cfg.seed).spawn(cfg.R)
    for r in range(cfg.R):
        sub = ss[r].spawn(2)
        rng_data = np.random.default_rng(sub[0])
        muestra = dgp.muestrear(cfg.n, rng_data)
        m_hat = momentos_incondicionales(muestra.X, muestra.Y, muestra.C, cfg.J)
        rho_acc.append(columnas_rho(A, cfg.n, m_hat))

        for j, est in enumerate(estimadores):
            res = est.fit(m_hat, A)
            solvers[j] = res.solver
            exitos[j].append(res.exito)
            residuos[j].append(res.residuo_final)
            viol[j].append(M.violacion_simplex(res.theta))
            front[j].append(M.en_frontera(res.theta))
            tvs[j].append(M.tv(res.theta, theta0))
            for f in funcionales:
                psis[j][f.name].append(f.value(res.theta))

        if hacer_bootstrap and idx_boot is not None:
            rng_boot = np.random.default_rng(sub[1])
            thetas_b, n_fallos = bootstrap_thetas(
                muestra, estimadores[idx_boot], A, cfg.B, rng_boot,
                cfg.estratificado, bootstrap_backend,
            )
            tasa_fallos_boot.append(n_fallos / cfg.B if cfg.B else float("nan"))
            for f in funcionales:
                vals = [f.value(th) for th in thetas_b]
                cis[f.name].append(ci_percentil(vals, cfg.alpha_ci))

    rho_medio = {k: float(np.mean([d[k] for d in rho_acc])) for k in rho_acc[0]}

    filas = []
    base = {
        **cfg.como_dict(),
        "config": cfg.nombre(),
        "rango_numerico": diag.rango_numerico,
        "tol_rango": diag.tol_rango,
        "sigma_max": diag.sigma_max,
        "sigma_mediana": diag.sigma_mediana,
        "sigma_min_pos": diag.sigma_min_pos,
        "kappa": diag.kappa,
        # columnas candidatas de ρ̂ (promedio sobre réplicas; ver diagnostico/rho.py)
        "rho_sqrtNmin_sigmin": rho_medio["rho_sqrtNmin_sigmin"],
        "rho_Nmin_over_kappa": rho_medio["rho_Nmin_over_kappa"],
        "rho_ess_sigmin2": rho_medio["rho_ess_sigmin2"],
        "N_min": rho_medio["N_min"],
        "ess": rho_medio["ess"],
    }

    for j, est in enumerate(estimadores):
        nivel_est = {
            "estimador": est.nombre,
            "solver": solvers[j],
            "tasa_convergencia": M.tasa_convergencia(exitos[j]),
            "residuo_medio": float(np.mean(residuos[j])),
            "viol_simplex_media": float(np.mean(viol[j])),
            "en_frontera_media": float(np.mean(front[j])),
            "tv_media": float(np.mean(tvs[j])),
        }
        es_boot = j == idx_boot and hacer_bootstrap
        for f in funcionales:
            ph = psis[j][f.name]
            fila = {
                **base, **nivel_est,
                "funcional": f.name,
                "psi0": psi0[f.name],
                "bias": M.bias_funcional(ph, psi0[f.name]),
                "rmse": M.rmse_funcional(ph, psi0[f.name]),
                "mc_se_bias": M.mc_se_media(ph),
            }
            if es_boot:
                cov = M.cobertura(cis[f.name], psi0[f.name])
                fila.update({
                    "cobertura": cov,
                    "mc_se_cobertura": M.mc_se_cobertura(cov, len(cis[f.name])),
                    "longitud_media_ci": M.longitud_media(cis[f.name]),
                    "tasa_fallos_boot": float(np.mean(tasa_fallos_boot))
                    if tasa_fallos_boot else float("nan"),
                })
            else:
                fila.update({
                    "cobertura": float("nan"),
                    "mc_se_cobertura": float("nan"),
                    "longitud_media_ci": float("nan"),
                    "tasa_fallos_boot": float("nan"),
                })
            filas.append(fila)
    return filas
