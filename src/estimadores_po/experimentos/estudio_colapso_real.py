"""Validación externa de la ley de colapso con el estimador REAL (Â estimada).

El estudio principal (estudio_colapso) usa A oráculo. Acá se confirma que la misma ley
RMSE≈c/ρ̂ con pendiente ≈ −1 se cumple con el estimador del paper Shingaki 2021 Caso 2, donde
la matriz P̂x se ESTIMA de los datos (la inestabilidad viene de invertir P̂x mal condicionada,
§3.1). Grilla densa (n, δ), funcional PNS=p(u2) (verdad 0.25). Si la pendiente sigue ≈ −1, el
resultado no es un artefacto del setting oráculo.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..dgp.shingaki2021 import DGPShingaki2021
from ..estimadores.paper.shingaki2021 import EstimadorShingaki2021, rho_caso2
from .estudio_colapso import ajuste_loglog, bootstrap_ci


def correr_grilla_real(ns, deltas, R, J=4, seed=0):
    est = EstimadorShingaki2021()
    filas = []
    for n in ns:
        for delta in deltas:
            dgp = DGPShingaki2021(delta=delta)
            rng = np.random.default_rng((seed, n, int(delta * 100)))
            errs, rho_nx, rho_cell, kaps = [], [], [], []
            for _ in range(R):
                mu = dgp.muestrear(n, rng)
                res = est.estimar(mu.X, mu.Y, mu.Z, mu.W)
                if not res.exito:
                    continue
                errs.append(abs(res.theta[1] - 0.25))
                d = rho_caso2(mu.X, mu.Y, mu.Z, mu.W)
                if d.get("valido"):
                    rho_nx.append(d["rho_sig_sqrtnx"]); rho_cell.append(d["rho_sig_sqrtcell"])
                    kaps.append(d["kappa_Px"])
            filas.append({
                "n": n, "delta": delta,
                "tv": float(np.sqrt(np.mean(np.square(errs)))),   # RMSE(PNS) (reusa col 'tv')
                "sigmin*sqrt(n)": float(np.median(rho_nx)),
                "sigmin*sqrt(Nmin)": float(np.median(rho_cell)),  # √(conteo mín de celda)
                "n (solo)": float(n),
                "kappa": float(np.median(kaps)),
            })
    return pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Colapso con el estimador real (paper).")
    ap.add_argument("--R", type=int, default=150)
    args = ap.parse_args(argv)
    ns = [500, 1000, 2000, 5000, 10000, 20000]
    deltas = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    df = correr_grilla_real(ns, deltas, args.R)
    print(f"Estimador REAL Shingaki Caso 2 — {len(df)} configs (n×δ={len(ns)}×{len(deltas)}), R={args.R}")
    print("RMSE(PNS) vs predictor (log-log):\n")
    print(f"{'predictor':22s} {'pendiente':>10s} {'R²':>7s}")
    for pred in ["sigmin*sqrt(n)", "sigmin*sqrt(Nmin)", "n (solo)"]:
        p, r = ajuste_loglog(df[pred].values, df["tv"].values)
        print(f"{pred:22s} {p:>10.3f} {r:>7.3f}")
    mejor = max(["sigmin*sqrt(n)", "sigmin*sqrt(Nmin)"],
                key=lambda k: ajuste_loglog(df[k].values, df["tv"].values)[1])
    (plo, phi), (rlo, rhi) = bootstrap_ci(df, mejor)
    p, r = ajuste_loglog(df[mejor].values, df["tv"].values)
    print(f"\nMEJOR (real): {mejor}  R²={r:.3f} [{rlo:.3f},{rhi:.3f}]  "
          f"pendiente={p:.3f} [{plo:.3f},{phi:.3f}]")
    print("(pendiente ≈ −1 con Â ESTIMADA ⇒ la ley no es artefacto del setting oráculo)")
    return df


if __name__ == "__main__":
    main()
