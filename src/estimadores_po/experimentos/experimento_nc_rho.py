"""¿ρ̂ generaliza al setting de non-compliance? (Kawakami et al. 2023).

Sweep chico (n, δ) — el estimador es caro (~3s/call). Verdad pr(u2)=0.25. Se mide si el mismo
escalar ρ̂=σ_min(P̂x|Q̂x)·√n_x rastrea el error del estimador al variar la fuerza del proxy δ
(eje de identificación) y n (sparsity). Demostración cualitativa (pocas configuraciones).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..dgp.kawakami2023 import DGPKawakami2023
from ..estimadores.paper.kawakami2023 import EstimadorKawakami2023, rho_nc
from .experimento_proxy import r2_loglog


def correr_sweep_nc(ns, deltas, R, n_starts=8, seed=0):
    est = EstimadorKawakami2023(n_starts=n_starts)
    filas = []
    for n in ns:
        for delta in deltas:
            dgp = DGPKawakami2023(delta=delta)
            rng = np.random.default_rng((seed, n, int(delta * 100)))
            err, rhos, kaps = [], [], []
            for _ in range(R):
                mu = dgp.muestrear(n, rng)
                res = est.estimar(mu.Z, mu.X, mu.Y, mu.W, rng=rng)
                if not res.exito:
                    continue
                err.append(abs(res.theta[1] - 0.25))
                d = rho_nc(mu.Z, mu.X, mu.Y, mu.W)
                rhos.append(d["rho_sig_sqrtnx"]); kaps.append(d["kappa"])
            filas.append({
                "n": n, "delta": delta,
                "rmse_pru2": float(np.sqrt(np.mean(np.square(err)))) if err else np.nan,
                "rho": float(np.median(rhos)) if rhos else np.nan,
                "kappa": float(np.median(kaps)) if kaps else np.nan,
            })
    return pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ρ̂ en non-compliance (chico).")
    ap.add_argument("--R", type=int, default=12)
    ap.add_argument("--n_starts", type=int, default=8)
    args = ap.parse_args(argv)
    df = correr_sweep_nc([1000, 4000], [0.40, 0.60, 0.85], args.R, args.n_starts)
    print("RMSE(pr u2) y ρ̂ por (n, δ) — verdad 0.25:")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nR² log-log RMSE vs ρ̂ = {r2_loglog(df['rho'], df['rmse_pru2']):.3f}  "
          f"| vs n solo = {r2_loglog(df['n'], df['rmse_pru2']):.3f}")
    return df


if __name__ == "__main__":
    main()
