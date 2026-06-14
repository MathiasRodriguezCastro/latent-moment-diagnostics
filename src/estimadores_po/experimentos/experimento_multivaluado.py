"""¿El escalar ρ̂ sigue colapsando el fase-diagrama al crecer el número de tipos latentes?

Generaliza la pregunta de C1 a L = K² tipos (K = categorías del outcome), en el problema de
momentos abstracto m = A·θ con A oráculo y estimador CLS sobre el simplex. Se barre K, n y la
fuerza del proxy δ, y se mide si la distancia de variación total (TV) entre θ̂ y θ0 colapsa
sobre ρ̂ = √N_min · σ_min(A) A TRAVÉS DE K — es decir, si el mismo escalar predice el error
aunque cambie la dimensión latente (K mueve sparsity e identificación a la vez).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..diagnostico.rho import columnas_rho
from ..dgp.abstracto import DGPAbstracto
from ..estimadores.cls import EstimadorCLS
from .experimento_proxy import r2_loglog

_RHO = "rho_sqrtNmin_sigmin"


def correr_sweep(Ks, ns, deltas, R: int, alpha_dgp: float = 1.0, seed: int = 0) -> list[dict]:
    est = EstimadorCLS(backend="slsqp")
    filas = []
    for K in Ks:
        L = K * K
        for n in ns:
            for delta in deltas:
                dgp = DGPAbstracto(L=L, delta=delta, alpha_dgp=alpha_dgp, dgp_seed=K)
                psi0 = float(dgp.theta0[: L // 2].sum())  # masa de la 1ª mitad (comparable entre K)
                rng = np.random.default_rng((seed, K, n, int(delta * 1000)))
                tvs, psis, rhos = [], [], []
                for _ in range(R):
                    mu = dgp.muestrear(n, rng)
                    th = est.fit(mu.m_hat, dgp.A).theta
                    tvs.append(0.5 * np.abs(th - dgp.theta0).sum())
                    psis.append(th[: L // 2].sum())
                    rhos.append(columnas_rho(dgp.A, n, mu.m_hat)[_RHO])
                filas.append({
                    "K": K, "L": L, "n": n, "delta": delta,
                    "tv_media": float(np.mean(tvs)),
                    "rmse_psi": float(np.sqrt(np.mean((np.array(psis) - psi0) ** 2))),
                    "rho": float(np.median(rhos)),
                    "sigma_min": float(columnas_rho(dgp.A, n, dgp.m0)["sigma_min_pos"]),
                })
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser(description="Colapso de ρ̂ con L=K² tipos (abstracto).")
    ap.add_argument("--R", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    Ks, ns, deltas = [2, 3, 4], [1000, 4000, 16000], [0.45, 0.65, 0.85]
    df = pd.DataFrame(correr_sweep(Ks, ns, deltas, args.R, seed=args.seed))

    print("TV media por (K, n, δ):")
    print(df.pivot_table(index=["K", "delta"], columns="n", values="tv_media")
          .to_string(float_format=lambda x: f"{x:.4f}"))

    print("\nColapso (R² log-log de TV vs predictor; 1.0 = colapso perfecto):")
    for nombre, col in [("ρ̂=σ_min·√N_min", "rho"), ("σ_min(A)", "sigma_min"),
                        ("K (solo)", "K"), ("n (solo)", "n")]:
        print(f"  {nombre:18s}: {r2_loglog(df[col], df['tv_media']):.3f}")

    print("\nTabla ordenada por ρ̂ (TV monótona ⇒ colapsa; K intercalado ⇒ vale a través de K):")
    print(df.sort_values("rho")[["K", "n", "delta", "rho", "tv_media"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df


if __name__ == "__main__":
    main()
