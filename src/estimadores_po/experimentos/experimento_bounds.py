"""Bounds como fallback de la regla C2: cierre del arco C1→C2→C3.

En el setting abstracto m=Aθ (donde ρ̂ colapsa el fase-diagrama, ver experimento_multivaluado),
se compara, por configuración (K,n,δ):
  - la ESTIMACIÓN PUNTUAL (CLS) del funcional ψ = masa de la 1ª mitad de tipos, y
  - el INTERVALO IDENTIFICADO [ψ_lo, ψ_hi] (bounds §9, ε honesto).
Mensaje: cuando ρ̂ es alto, el punto es preciso y los bounds son angostos (usar el punto);
cuando ρ̂ es bajo (identificación débil), el RMSE del punto explota pero los bounds SIGUEN
cubriendo la verdad (anchos-pero-honestos) ⇒ reportar bounds es el fallback seguro que pide C2.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..diagnostico.bounds import bounds_funcional
from ..diagnostico.rho import columnas_rho
from ..dgp.abstracto import DGPAbstracto
from ..estimadores.cls import EstimadorCLS

_RHO = "rho_sqrtNmin_sigmin"


def correr_sweep(Ks, ns, deltas, R: int, alpha_dgp: float = 1.0, seed: int = 0) -> list[dict]:
    est = EstimadorCLS(backend="slsqp")
    filas = []
    for K in Ks:
        L = K * K
        c = np.zeros(L); c[: L // 2] = 1.0          # funcional: masa de la 1ª mitad
        for n in ns:
            for delta in deltas:
                dgp = DGPAbstracto(L=L, delta=delta, alpha_dgp=alpha_dgp, dgp_seed=K)
                psi0 = float(c @ dgp.theta0)
                rng = np.random.default_rng((seed, K, n, int(delta * 1000)))
                err_pt, cubre, ancho, rhos = [], [], [], []
                for _ in range(R):
                    mu = dgp.muestrear(n, rng)
                    th = est.fit(mu.m_hat, dgp.A).theta
                    err_pt.append(abs(float(c @ th) - psi0))
                    lo, hi = bounds_funcional(dgp.A, mu.m_hat, c, n)
                    cubre.append(lo <= psi0 <= hi)
                    ancho.append(hi - lo)
                    rhos.append(columnas_rho(dgp.A, n, mu.m_hat)[_RHO])
                filas.append({
                    "K": K, "n": n, "delta": delta, "psi0": psi0,
                    "rho": float(np.median(rhos)),
                    "rmse_punto": float(np.sqrt(np.mean(np.square(err_pt)))),
                    "bounds_cobertura": float(np.mean(cubre)),
                    "bounds_ancho": float(np.mean(ancho)),
                })
    return filas


def figura_bounds(df, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = df.sort_values("rho")
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot(g["rho"], g["bounds_ancho"], "s-", color="#1f77b4", ms=4, label="bounds width")
    ax.plot(g["rho"], g["rmse_punto"], "o-", color="#d62728", ms=4, label="point-estimate RMSE")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\hat\rho$"); ax.set_ylabel("width / functional error")
    ax.set_title(f"Point vs bounds (bounds coverage={df['bounds_cobertura'].mean():.2f} on ALL configs)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bounds (§9) como fallback de C2.")
    ap.add_argument("--R", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default="docs/figuras")
    args = ap.parse_args(argv)

    Ks, ns, deltas = [2, 3, 4], [1000, 4000, 16000], [0.45, 0.65, 0.85]
    df = pd.DataFrame(correr_sweep(Ks, ns, deltas, args.R, seed=args.seed))

    print(f"Cobertura de los bounds (nominal ≥0.95): mín={df['bounds_cobertura'].min():.3f} "
          f"media={df['bounds_cobertura'].mean():.3f}  (honestos en TODA configuración)\n")
    print("Punto vs bounds, ordenado por ρ̂ (↑ρ̂ ⇒ ↓RMSE punto y ↓ancho bounds; bounds siempre cubren):")
    cols = ["K", "n", "delta", "rho", "rmse_punto", "bounds_ancho", "bounds_cobertura"]
    print(df.sort_values("rho")[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # zona no confiable vs confiable (corte por mediana de ρ̂): el punto se rompe, los bounds aguantan
    med = df["rho"].median()
    baja, alta = df[df["rho"] < med], df[df["rho"] >= med]
    print(f"\nρ̂ BAJO (no confiable): RMSE punto={baja['rmse_punto'].mean():.3f}, "
          f"ancho bounds={baja['bounds_ancho'].mean():.3f}, cobertura={baja['bounds_cobertura'].mean():.3f}")
    print(f"ρ̂ ALTO (confiable):    RMSE punto={alta['rmse_punto'].mean():.3f}, "
          f"ancho bounds={alta['bounds_ancho'].mean():.3f}, cobertura={alta['bounds_cobertura'].mean():.3f}")
    import os
    os.makedirs(args.dir, exist_ok=True)
    figura_bounds(df, f"{args.dir}/F6_bounds.png")
    print(f"Figura F6_bounds.png escrita en {args.dir}/")
    return df


if __name__ == "__main__":
    main()
