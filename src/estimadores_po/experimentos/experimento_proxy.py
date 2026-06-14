"""Experimento 3 + escalar ρ̂ (C1) + cobertura: el corazón de la contribución.

Con el estimador TITULAR (Shingaki–Kuroki 2021, Caso 2) sobre su propio DGP se barre:
  - eje SPARSITY:        tamaño muestral n
  - eje IDENTIFICACIÓN:  fuerza del proxy δ (δ→1/J ⇒ P̂x singular, Condición 6 falla)
La verdad PNS = p(u2) = 0.25 NO cambia con δ.

Entregable C1 — escalar ρ̂: se contrastan candidatos que combinan conteo por celda
(sparsity) y condición de P̂x (identificación), y se mide si COLAPSAN el fase-diagrama
(n,δ): si RMSE(PNS) cae sobre una única curva al graficarse contra ρ̂ (alto R² log-log),
mientras que n o δ por separado NO colapsan, entonces ρ̂ predice la ruptura. (§8, §10.9 del diseño.)

Inferencia — cobertura: bootstrap percentil de PNS; se reporta cómo la cobertura se degrada
en la zona de proxy débil (conexión proxy débil ↔ instrumento débil).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from ..dgp.shingaki2021 import DGPShingaki2021
from ..estimadores.paper.shingaki2021 import (
    EstimadorShingaki2021,
    condicion_Px,
    rho_caso2,
)

_N_CELDAS = 2 * 2 * 4 * 4
_RHOS = ["rho_sig_sqrtnx", "rho_sig_sqrtcell", "rho_sqrtnx_over_k", "rho_sqrtcell_over_k"]


def _tasa_celdas_vacias(mu) -> float:
    idx = mu.X * 32 + mu.Y * 16 + mu.Z * 4 + mu.W
    return float(np.mean(np.bincount(idx, minlength=_N_CELDAS) == 0))


def _bootstrap_ci_pns(mu, est, B, rng, alpha=0.05):
    vals = []
    n = mu.n
    for _ in range(B):
        idx = rng.integers(0, n, n)
        r = est.estimar(mu.X[idx], mu.Y[idx], mu.Z[idx], mu.W[idx])
        if r.exito and np.isfinite(r.theta[1]):
            vals.append(r.theta[1])
    if len(vals) < 2:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def correr_sweep(ns, deltas, R: int, seed: int = 0, con_bootstrap=False, B: int = 99) -> list[dict]:
    est = EstimadorShingaki2021()
    filas = []
    for n in ns:
        for delta in deltas:
            dgp = DGPShingaki2021(delta=delta)
            psi0 = float(dgp.theta0[1])  # PNS = 0.25
            rng = np.random.default_rng((seed, n, int(delta * 1000)))
            pns, kappas, vacias = [], [], []
            rho_acc = {k: [] for k in _RHOS}
            cis = []
            fallos = 0
            for _ in range(R):
                mu = dgp.muestrear(n, rng)
                res = est.estimar(mu.X, mu.Y, mu.Z, mu.W)
                if not res.exito:
                    fallos += 1
                    continue
                pns.append(res.theta[1])
                k1, k0 = condicion_Px(mu.X, mu.Y, mu.Z, mu.W)
                kappas.append(max(k1, k0))
                vacias.append(_tasa_celdas_vacias(mu))
                d = rho_caso2(mu.X, mu.Y, mu.Z, mu.W)
                if d.get("valido"):
                    for k in _RHOS:
                        rho_acc[k].append(d[k])
                if con_bootstrap:
                    cis.append(_bootstrap_ci_pns(mu, est, B, rng))
            pns = np.asarray(pns)
            fila = {
                "n": n, "delta": delta, "R": R, "psi0_PNS": psi0,
                "rmse_PNS": float(np.sqrt(np.mean((pns - psi0) ** 2))) if pns.size else float("nan"),
                "bias_PNS": float(pns.mean() - psi0) if pns.size else float("nan"),
                "mc_se_rmse": float(pns.std() / np.sqrt(max(pns.size, 1))) if pns.size else float("nan"),
                "kappa_Px_mediana": float(np.median(kappas)) if kappas else float("inf"),
                "celdas_vacias": float(np.mean(vacias)) if vacias else float("nan"),
                "tasa_fallos": fallos / R,
            }
            for k in _RHOS:
                fila[k] = float(np.median(rho_acc[k])) if rho_acc[k] else float("nan")
            if con_bootstrap and cis:
                cubre = [lo <= psi0 <= hi for lo, hi in cis if np.isfinite(lo) and np.isfinite(hi)]
                largos = [hi - lo for lo, hi in cis if np.isfinite(lo) and np.isfinite(hi)]
                cov = float(np.mean(cubre)) if cubre else float("nan")
                fila.update({
                    "cobertura": cov,
                    "mc_se_cobertura": float(np.sqrt(cov * (1 - cov) / len(cubre))) if cubre else float("nan"),
                    "longitud_ci": float(np.mean(largos)) if largos else float("nan"),
                    "ci_degenerados": float(np.mean([not (np.isfinite(lo) and np.isfinite(hi)) for lo, hi in cis])),
                })
            filas.append(fila)
    return filas


def r2_loglog(x, y) -> float:
    """R² de un ajuste lineal log(y) ~ log(x): mide cuán bien x colapsa y a una curva."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    lx, ly = np.log(x[m]), np.log(y[m])
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    ss_res = np.sum((ly - A @ coef) ** 2)
    ss_tot = np.sum((ly - ly.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def analisis_colapso(df: pd.DataFrame) -> pd.DataFrame:
    """R² log-log de RMSE vs cada candidato ρ̂ y vs n/δ solos (mayor R² = mejor colapso)."""
    rmse = df["rmse_PNS"].values
    filas = []
    for k in _RHOS:
        filas.append({"predictor": k, "R2_loglog": r2_loglog(df[k].values, rmse)})
    filas.append({"predictor": "n (solo)", "R2_loglog": r2_loglog(df["n"].values, rmse)})
    filas.append({"predictor": "delta (solo)", "R2_loglog": r2_loglog(df["delta"].values, rmse)})
    filas.append({"predictor": "kappa_Px (solo)", "R2_loglog": r2_loglog(df["kappa_Px_mediana"].values, rmse)})
    return pd.DataFrame(filas).sort_values("R2_loglog", ascending=False).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sweep (n,δ) + escalar ρ̂ + cobertura (Shingaki Caso 2).")
    ap.add_argument("--salida", default="results/sweep_proxy.csv")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--B", type=int, default=99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sin-bootstrap", action="store_true")
    args = ap.parse_args(argv)

    ns = [500, 2000, 10000]
    deltas = [0.30, 0.50, 0.70, 0.90]
    filas = correr_sweep(ns, deltas, args.R, args.seed,
                         con_bootstrap=not args.sin_bootstrap, B=args.B)
    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    df.to_csv(args.salida, index=False)
    print(f"Escrito {len(df)} filas en {args.salida}\n")

    print("RMSE(PNS) por (δ filas, n columnas) — verdad PNS=0.25:")
    print(df.pivot(index="delta", columns="n", values="rmse_PNS").to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n== Escalar ρ̂ (C1): colapso del fase-diagrama ==")
    col = analisis_colapso(df)
    print(col.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    mejor = col.iloc[0]["predictor"]
    print(f"\nMejor predictor: {mejor}. Tabla ordenada por {mejor} "
          "(monótona en RMSE ⇒ colapsa; n y δ intercalados ⇒ combina ambos modos):")
    cols = ["n", "delta", mejor, "rmse_PNS"] + (["cobertura"] if "cobertura" in df else [])
    print(df.sort_values(mejor)[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if "cobertura" in df:
        print("\n== Cobertura del IC bootstrap 95% (verdad 0.95) ==")
        print(df.pivot(index="delta", columns="n", values="cobertura").to_string(float_format=lambda x: f"{x:.2f}"))
        print("Longitud media del IC por (δ, n):")
        print(df.pivot(index="delta", columns="n", values="longitud_ci").to_string(float_format=lambda x: f"{x:.3f}"))
    return df


if __name__ == "__main__":
    main()
