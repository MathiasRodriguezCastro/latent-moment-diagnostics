"""Entregable C3: inferencia robusta donde el bootstrap ingenuo falla.

C1 mostró que el bootstrap ingenuo es engañoso en la zona de proxy débil (IC vacuo) y queda
anticonservador cerca de la frontera del simplex (Andrews, 2000). C3 compara el bootstrap
contra dos alternativas, midiendo COBERTURA y LONGITUD del IC en dos regímenes:

  Métodos:
   - bootstrap no-paramétrico (ingenuo) — referencia.
   - subsampling m-out-of-n (Politis–Romano): consistente en la frontera; m = n^β.
   - bayesiano: posterior Dirichlet sobre las 64 celdas (X,Y,Z,W), propagado por el estimador.

  Regímenes:
   - FRONTERA: PNS = p(u2) ≈ 0.05 (cerca de 0), proxy fuerte (identificado) — acá el bootstrap
     ingenuo subcubre y las alternativas deberían recuperar cobertura.
   - PROXY DÉBIL: PNS = 0.25, δ chico — ningún método puede ser preciso (no identificado); la
     LONGITUD del IC es el diagnóstico honesto, no la cobertura.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..dgp.shingaki2021 import DGPShingaki2021
from ..estimadores.paper.shingaki2021 import EstimadorShingaki2021, estimar_desde_probs

_PNS = 1  # índice de p(u2)=PNS en θ=(π11,π10,π01,π00)


def _pns(est, X, Y, Z, W):
    r = est.estimar(X, Y, Z, W)
    return r.theta[_PNS] if r.exito else np.nan


def _ci(vals, alpha):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size < 2:
        return (np.nan, np.nan)
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def ci_bootstrap(mu, est, B, rng, alpha=0.05):
    n = mu.n
    vals = [_pns(est, mu.X[i], mu.Y[i], mu.Z[i], mu.W[i])
            for i in (rng.integers(0, n, n) for _ in range(B))]
    return _ci(vals, alpha)


def ci_subsampling(mu, est, B, rng, alpha=0.05, beta=0.7):
    """IC por subsampling m-out-of-n: la dist. de √m(θ_m−θ_n) aproxima la de √n(θ_n−θ0)."""
    n = mu.n
    m = max(20, int(n ** beta))
    theta_n = _pns(est, mu.X, mu.Y, mu.Z, mu.W)
    if not np.isfinite(theta_n):
        return (np.nan, np.nan)
    L = []
    for _ in range(B):
        i = rng.choice(n, m, replace=False)
        tm = _pns(est, mu.X[i], mu.Y[i], mu.Z[i], mu.W[i])
        if np.isfinite(tm):
            L.append(np.sqrt(m) * (tm - theta_n))
    if len(L) < 2:
        return (np.nan, np.nan)
    qlo, qhi = np.quantile(L, alpha / 2), np.quantile(L, 1 - alpha / 2)
    return (theta_n - qhi / np.sqrt(n), theta_n - qlo / np.sqrt(n))


def ci_bayes(mu, B, rng, alpha=0.05, a=0.5):
    """Intervalo creíble: posterior Dirichlet(conteos+a) sobre las 64 celdas → PNS."""
    idx = mu.X * 32 + mu.Y * 16 + mu.Z * 4 + mu.W
    counts = np.bincount(idx, minlength=64).astype(float)
    vals = []
    for _ in range(B):
        p = rng.dirichlet(counts + a)
        try:
            vals.append(estimar_desde_probs(p)[_PNS])
        except np.linalg.LinAlgError:
            continue
    return _ci(vals, alpha)


def comparar_regimen(p_U, delta, n, R, B, rng, alpha=0.05, B_bayes=None):
    B_bayes = B_bayes or 2 * B
    dgp = DGPShingaki2021(p_U=p_U, delta=delta)
    psi0 = float(dgp.theta0[_PNS])
    est = EstimadorShingaki2021()
    metodos = {
        "bootstrap": lambda mu: ci_bootstrap(mu, est, B, rng, alpha),
        "subsampling": lambda mu: ci_subsampling(mu, est, B, rng, alpha),
        "bayes": lambda mu: ci_bayes(mu, B_bayes, rng, alpha),
    }
    acc = {k: {"cubre": [], "largo": [], "degen": 0} for k in metodos}
    for _ in range(R):
        mu = dgp.muestrear(n, rng)
        for k, f in metodos.items():
            lo, hi = f(mu)
            if np.isfinite(lo) and np.isfinite(hi):
                acc[k]["cubre"].append(lo <= psi0 <= hi)
                acc[k]["largo"].append(hi - lo)
            else:
                acc[k]["degen"] += 1
    filas = []
    for k, d in acc.items():
        cov = float(np.mean(d["cubre"])) if d["cubre"] else np.nan
        filas.append({
            "metodo": k, "psi0_PNS": psi0,
            "cobertura": cov,
            "mc_se_cob": float(np.sqrt(cov * (1 - cov) / len(d["cubre"]))) if d["cubre"] else np.nan,
            "longitud_media": float(np.mean(d["largo"])) if d["largo"] else np.nan,
            "tasa_degenerados": d["degen"] / R,
        })
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser(description="C3: bootstrap vs subsampling vs bayes.")
    ap.add_argument("--R", type=int, default=120)
    ap.add_argument("--B", type=int, default=80)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default="docs/figuras")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    regimenes = [
        ("BOUNDARY (PNS≈0.05, δ=0.9 strong)", [0.45, 0.05, 0.45, 0.05], 0.9),
        ("WEAK PROXY (PNS=0.25, δ=0.3)", None, 0.3),
    ]
    dfs = {}
    for nombre, p_U, delta in regimenes:
        df = pd.DataFrame(comparar_regimen(p_U, delta, args.n, args.R, args.B, rng))
        dfs[nombre.split(" (")[0]] = df
        print(f"\n== {nombre}  (n={args.n}, R={args.R}, nominal 0.95) ==")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    import os
    os.makedirs(args.dir, exist_ok=True)
    figura_c3(dfs, f"{args.dir}/F7_inferencia.png")
    print(f"\nFigura F7_inferencia.png escrita en {args.dir}/")


def figura_c3(dfs, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    regs = list(dfs); metodos = list(dfs[regs[0]]["metodo"])
    col = {"bootstrap": "#1f77b4", "subsampling": "#ff7f0e", "bayes": "#2ca02c"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
    x = np.arange(len(regs)); w = 0.25
    for i, met in enumerate(metodos):
        cov = [dfs[r].set_index("metodo").loc[met, "cobertura"] for r in regs]
        lar = [dfs[r].set_index("metodo").loc[met, "longitud_media"] for r in regs]
        a1.bar(x + (i - 1) * w, cov, w, color=col.get(met), label=met)
        a2.bar(x + (i - 1) * w, lar, w, color=col.get(met), label=met)
    a1.axhline(0.95, ls="--", color="k", lw=1)
    a1.set_xticks(x); a1.set_xticklabels(regs, fontsize=8); a1.set_ylabel("coverage")
    a1.set_title("Coverage (nominal 0.95)"); a1.legend(fontsize=7, frameon=False)
    a2.axhline(1.0, ls=":", color="gray", lw=1)
    a2.set_xticks(x); a2.set_xticklabels(regs, fontsize=8); a2.set_ylabel("mean CI length")
    a2.set_title("Length (≈1.0 = all [0,1], vacuous)")
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
