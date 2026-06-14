"""Estudio de colapso RIGUROSO del fase-diagrama (resultado central, calidad paper).

Tesis: existe un escalar computable ρ̂ tal que el error del estimador colapsa a una curva
RMSE ≈ c/ρ̂ a través de configuraciones (n, K, δ) muy distintas. La teoría (delta-method) predice

    ‖θ̂ − θ0‖ ≈ ‖A⁺‖·‖m̂−m‖ ~ 1/(σ_min(A)·√n),

es decir ρ̂ = σ_min(A)·√n y RMSE·ρ̂ ≈ cte (pendiente log-log = −1). Se barre una grilla densa,
se ajusta log(TV) ~ log(ρ̂) y se reporta PENDIENTE (≈−1 confirma la teoría), R² y su CI bootstrap,
comparando ρ̂ contra n, δ y κ por separado (que NO colapsan).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from ..dgp.abstracto import DGPAbstracto
from ..estimadores.cls import EstimadorCLS

# candidatos a ρ̂ (mayor = más estable). "sigmin*sqrt(Nmin)" usa el mínimo POBLACIONAL m_min,0
# (= ρ0 oráculo); "sigmin*sqrt(Nmin_emp)" usa el mínimo EMPÍRICO m̂_min (= ρ̂ computable de datos),
# ver §"ρ0 vs ρ̂" del paper.
CANDIDATOS = {
    "sigmin*sqrt(n)": lambda d: d["sigmin"] * np.sqrt(d["n"]),
    "sigmin*sqrt(Nmin)": lambda d: d["sigmin"] * np.sqrt(d["Nmin"]),           # ρ0 (poblacional)
    "sigmin*sqrt(Nmin_emp)": lambda d: d["sigmin"] * np.sqrt(d["Nmin_emp"]),   # ρ̂ (empírico)
    "sqrt(n)/kappa": lambda d: np.sqrt(d["n"]) / d["kappa"],
    "n (solo)": lambda d: float(d["n"]),
    "1/kappa (solo)": lambda d: 1.0 / d["kappa"],
    "delta (solo)": lambda d: d["delta"],
}


def correr_grilla(Ks, ns, deltas, R, seed=0, theta0_fn=None):
    """theta0_fn(K)->θ0 permite otras familias de DGP (C/D/E); por defecto Dirichlet."""
    est = EstimadorCLS(backend="slsqp")
    filas = []
    for K in Ks:
        L = K * K
        for n in ns:
            for delta in deltas:
                th0 = None if theta0_fn is None else theta0_fn(K)
                dgp = DGPAbstracto(L=L, delta=delta, alpha_dgp=1.0, dgp_seed=K, theta0=th0)
                sv = np.linalg.svd(dgp.A, compute_uv=False)
                sigmin = float(sv[-1]); kappa = float(sv[0] / sv[-1])
                rng = np.random.default_rng((seed, K, n, int(delta * 100)))
                tvs, mmin_emp = [], []
                for _ in range(R):
                    mu = dgp.muestrear(n, rng)
                    th = est.fit(mu.m_hat, dgp.A).theta
                    tvs.append(0.5 * np.abs(th - dgp.theta0).sum())
                    mmin_emp.append(float(mu.m_hat.min()))
                tvs = np.array(tvs)
                Nmin = n * float(dgp.m0.min())               # poblacional (ρ0)
                Nmin_emp = n * float(np.median(mmin_emp))     # empírico (ρ̂)
                filas.append({
                    "K": K, "L": L, "n": n, "delta": delta,
                    "sigmin": sigmin, "kappa": kappa, "Nmin": Nmin, "Nmin_emp": Nmin_emp,
                    "tv": float(tvs.mean()), "tv_se": float(tvs.std() / np.sqrt(R)),
                })
    df = pd.DataFrame(filas)
    for nombre, f in CANDIDATOS.items():
        df[nombre] = df.apply(f, axis=1)
    return df


def ajuste_loglog(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    lx, ly = np.log(x[m]), np.log(y[m])
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    r2 = 1 - np.sum((ly - A @ coef) ** 2) / np.sum((ly - ly.mean()) ** 2)
    return float(coef[0]), float(r2)   # (pendiente, R²)


def descomposicion_modos(df, B=2000, seed=0):
    """Regresión log(TV) ~ log(σ_min) + log(N_min): separa los dos modos de falla.

    La teoría predice exponente −1 para σ_min (identificación) y −½ para N_min (sparsity).
    Devuelve (coef_sigmin, coef_Nmin, R², IC95 de cada coef).
    """
    y = np.log(df["tv"].values)
    M = np.vstack([np.log(df["sigmin"].values), np.log(df["Nmin"].values),
                   np.ones(len(df))]).T
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    r2 = 1 - np.sum((y - M @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        s = rng.choice(len(y), len(y), replace=True)
        c, *_ = np.linalg.lstsq(M[s], y[s], rcond=None)
        bs.append(c[:2])
    bs = np.array(bs)
    ci = lambda j: (float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975)))
    return {"coef_sigmin": float(coef[0]), "ci_sigmin": ci(0),
            "coef_Nmin": float(coef[1]), "ci_Nmin": ci(1), "R2": float(r2)}


def residuos_estructura(df, exp_sigmin, exp_Nmin):
    """¿Los residuos del ajuste TV ~ ρ̂ (con exponentes dados) tienen estructura en K,n,δ?

    Si el escalar captura todo, los residuos no deben explicarse por los factores (R²_resid≈0).
    Devuelve R² de la regresión residuo ~ (log K, log n, log δ) y las correlaciones marginales.
    """
    ly = np.log(df["tv"].values)
    lrho = exp_sigmin * np.log(df["sigmin"].values) + exp_Nmin * np.log(df["Nmin"].values)
    A = np.vstack([lrho, np.ones(len(df))]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    resid = ly - A @ coef
    corr = {f: float(np.corrcoef(resid, np.log(df[f].values))[0, 1]) for f in ("K", "n", "delta")}
    M = np.vstack([np.log(df["K"]), np.log(df["n"]), np.log(df["delta"]), np.ones(len(df))]).T
    c2, *_ = np.linalg.lstsq(M, resid, rcond=None)
    r2 = 1 - np.sum((resid - M @ c2) ** 2) / np.sum((resid - resid.mean()) ** 2)
    return {"r2_resid": float(r2), "corr": corr}


def bootstrap_ci(df, pred, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    pend, r2 = [], []
    idx = np.arange(len(df))
    for _ in range(B):
        s = rng.choice(idx, len(idx), replace=True)
        p, r = ajuste_loglog(df[pred].values[s], df["tv"].values[s])
        pend.append(p); r2.append(r)
    q = lambda a, lo, hi: (float(np.quantile(a, lo)), float(np.quantile(a, hi)))
    return q(pend, .025, .975), q(r2, .025, .975)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Estudio de colapso riguroso (paper).")
    ap.add_argument("--R", type=int, default=150)
    ap.add_argument("--salida", default="results/estudio_colapso.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    Ks = [2, 3, 4, 5]
    ns = [500, 1000, 2000, 5000, 10000, 20000]
    deltas = [0.40, 0.55, 0.70, 0.85]
    df = correr_grilla(Ks, ns, deltas, args.R, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    df.to_csv(args.salida, index=False)
    print(f"{len(df)} configuraciones (K×n×δ = {len(Ks)}×{len(ns)}×{len(deltas)}), R={args.R}\n")

    print(f"{'predictor':22s} {'pendiente':>10s} {'R²':>7s}")
    res = {}
    for pred in CANDIDATOS:
        p, r = ajuste_loglog(df[pred].values, df["tv"].values)
        res[pred] = (p, r)
        print(f"{pred:22s} {p:>10.3f} {r:>7.3f}")

    mejor = max(res, key=lambda k: res[k][1])
    (plo, phi), (rlo, rhi) = bootstrap_ci(df, mejor)
    print(f"\nMEJOR: {mejor}  R²={res[mejor][1]:.3f} [{rlo:.3f},{rhi:.3f}]  "
          f"pendiente={res[mejor][0]:.3f} [{plo:.3f},{phi:.3f}]")
    print("(pendiente ≈ −1 ⇒ RMSE·ρ̂ ≈ constante, como predice la teoría delta-method)")

    d = descomposicion_modos(df)
    print(f"\nDescomposición de los dos modos (regresión log TV ~ log σ_min + log N_min, R²={d['R2']:.3f}):")
    print(f"  identificación  coef log σ_min = {d['coef_sigmin']:.3f} {d['ci_sigmin']}  (teoría −1)")
    print(f"  sparsity        coef log N_min = {d['coef_Nmin']:.3f} {d['ci_Nmin']}  (teoría −0.5)")
    return df


if __name__ == "__main__":
    main()
