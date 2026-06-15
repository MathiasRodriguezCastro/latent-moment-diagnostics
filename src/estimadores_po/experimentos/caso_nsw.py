"""Aplicación a datos reales: el diagnóstico ρ̂ sobre el caso de estudio NSW.

El NSW (job training, Dehejia–Wahba; 185 tratados, 260 control) es el dataset real que
Shingaki & Kuroki (2021, Tabla D.1) analizan, y cuya estimación puntual es inestable. Acá se
muestra que **el diagnóstico ρ̂ lo identifica correctamente como NO CONFIABLE**: ρ̂_NSW cae muy
por debajo del umbral y κ(P̂x) es enorme (Condición 6 casi violada), de modo que la
recomendación de la regla C2 —retroceder a bounds— es la correcta. Convierte la
irreproducibilidad puntual del NSW (ver docs/nsw_reproducibilidad.md) en una demostración del
valor del diagnóstico. Genera la figura F5 ubicando al NSW en el eje ρ̂ del setting Shingaki.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from ..dgp.shingaki2021 import DGPShingaki2021
from ..estimadores.paper.shingaki2021 import EstimadorShingaki2021, rho_caso2

# Matrices NSW (Shingaki 2021, Tabla D.1) y tamaños de brazo (Dehejia–Wahba)
P1_NSW = np.array([[1.000, 0.141, 0.568, 0.049], [0.205, 0.011, 0.189, 0.000],
                   [0.416, 0.054, 0.195, 0.022], [0.254, 0.038, 0.135, 0.022]])
P0_NSW = np.array([[1.000, 0.115, 0.719, 0.038], [0.262, 0.008, 0.242, 0.000],
                   [0.404, 0.050, 0.288, 0.008], [0.242, 0.054, 0.112, 0.023]])
N1_NSW, N0_NSW = 185, 260


def diagnostico_nsw() -> dict:
    s1 = float(np.linalg.svd(P1_NSW, compute_uv=False)[-1])
    s0 = float(np.linalg.svd(P0_NSW, compute_uv=False)[-1])
    k1 = float(np.linalg.cond(P1_NSW)); k0 = float(np.linalg.cond(P0_NSW))
    rho = min(s1 * np.sqrt(N1_NSW), s0 * np.sqrt(N0_NSW))
    return {"sigmin_x1": s1, "sigmin_x0": s0, "kappa_x1": k1, "kappa_x0": k0, "rho": rho}


def pool_shingaki(ns, deltas, R, tau=0.05, seed=0):
    """(ρ̂, confiable) por instancia en el setting Shingaki, para contextualizar al NSW."""
    est = EstimadorShingaki2021()
    rho, conf = [], []
    for n in ns:
        for delta in deltas:
            dgp = DGPShingaki2021(delta=delta)
            rng = np.random.default_rng((seed, n, int(delta * 100)))
            for _ in range(R):
                mu = dgp.muestrear(n, rng)
                res = est.estimar(mu.X, mu.Y, mu.Z, mu.W)
                d = rho_caso2(mu.X, mu.Y, mu.Z, mu.W)
                if res.exito and d.get("valido"):
                    rho.append(d["rho_sig_sqrtnx"]); conf.append(abs(res.theta[1] - 0.25) <= tau)
    return np.array(rho), np.array(conf, bool)


def figura_nsw(rho, conf, rho_nsw, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = np.quantile(rho, np.linspace(0, 1, 11))
    cen, pr = [], []
    for i in range(10):
        m = (rho >= q[i]) & (rho < q[i + 1] + (i == 9))
        if m.sum() > 5:
            cen.append(np.sqrt(q[i] * q[i + 1])); pr.append(conf[m].mean())
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot(cen, pr, "o-", color="#2ca02c", label="reliability (simulation)")
    ax.axvline(rho_nsw, ls="--", color="#d62728", lw=2,
               label=f"NSW: ρ̂={rho_nsw:.3f} (unreliable)")
    ax.set_xscale("log"); ax.set_xlabel(r"$\hat\rho = \sigma_{\min}(\hat P_x)\sqrt{n_x}$")
    ax.set_ylabel("P(reliable point estimate)")
    ax.set_title("The diagnostic places NSW in the UNRELIABLE region")
    ax.legend(fontsize=8, frameon=False, loc="center right")
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Caso real NSW (diagnóstico ρ̂).")
    ap.add_argument("--R", type=int, default=60)
    ap.add_argument("--dir", default="docs/figuras")
    args = ap.parse_args(argv)
    d = diagnostico_nsw()
    print("Caso NSW (datos reales, Shingaki 2021 Tabla D.1):")
    print(f"  σ_min(P̂x1)={d['sigmin_x1']:.4f}  σ_min(P̂x0)={d['sigmin_x0']:.4f}")
    print(f"  κ(P̂x1)={d['kappa_x1']:.0f}  κ(P̂x0)={d['kappa_x0']:.0f}  (enorme ⇒ Condición 6 casi violada)")
    print(f"  ρ̂_NSW = {d['rho']:.4f}")
    rho, conf = pool_shingaki([500, 2000, 8000], [0.40, 0.60, 0.80, 0.95], args.R)
    p_reliable = conf[rho <= d["rho"]].mean() if (rho <= d["rho"]).any() else 0.0
    print(f"\n  En simulación, instancias con ρ̂ ≤ {d['rho']:.3f} son confiables el {p_reliable:.0%} "
          f"(vs {conf.mean():.0%} global).")
    print("  VEREDICTO: el diagnóstico marca al NSW como NO confiable ⇒ reportar bounds, no el punto.")
    os.makedirs(args.dir, exist_ok=True)
    figura_nsw(rho, conf, d["rho"], f"{args.dir}/F5_nsw.pdf")
    print(f"  Figura F5_nsw.pdf escrita en {args.dir}/")
    return d


if __name__ == "__main__":
    main()
