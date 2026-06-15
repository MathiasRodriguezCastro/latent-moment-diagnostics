"""Evaluación RIGUROSA de la regla diagnóstica C2 (calidad paper).

A nivel de instancia (un solo dataset): ¿predice ρ̂ si la estimación puntual es confiable
(error ≤ τ)? Se arma un pool denso sobre (K, n, δ), se mide el AUC de ρ̂ con CI bootstrap —
comparado con n y 1/κ por separado—, se ajusta el umbral por Youden y se valida la regla
HELD-OUT por configuración (entrenar el umbral en otras configs, evaluar en la retenida).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from ..dgp.abstracto import DGPAbstracto
from ..estimadores.cls import EstimadorCLS
from .diagnostico_c2 import _metricas, auc, mejor_umbral


def correr_pool(Ks, ns, deltas, R, tau=0.05, seed=0):
    est = EstimadorCLS(backend="slsqp")
    filas = []
    for K in Ks:
        L = K * K
        for n in ns:
            for delta in deltas:
                dgp = DGPAbstracto(L=L, delta=delta, alpha_dgp=1.0, dgp_seed=K)
                sigmin = float(np.linalg.svd(dgp.A, compute_uv=False)[-1])
                kappa = float(np.linalg.cond(dgp.A))
                rng = np.random.default_rng((seed, K, n, int(delta * 100)))
                for _ in range(R):
                    mu = dgp.muestrear(n, rng)
                    th = est.fit(mu.m_hat, dgp.A).theta
                    tv = 0.5 * np.abs(th - dgp.theta0).sum()
                    Nmin = n * float(mu.m_hat.min())
                    residuo = float(np.linalg.norm(dgp.A @ th - mu.m_hat))  # ajuste de momentos
                    filas.append({
                        "K": K, "n": n, "delta": delta,
                        "rho": sigmin * np.sqrt(max(Nmin, 0)),
                        "kappa": kappa, "residuo": residuo, "tv": float(tv),
                        "confiable": bool(tv <= tau),
                    })
    return pd.DataFrame(filas)


def auc_bootstrap(score, label, B=2000, seed=0):
    score = np.asarray(score, float); label = np.asarray(label, bool)
    rng = np.random.default_rng(seed)
    a0 = auc(score, label)
    idx = np.arange(len(label))
    aucs = [auc(score[s], label[s]) for s in
            (rng.choice(idx, len(idx), replace=True) for _ in range(B))]
    aucs = [a for a in aucs if np.isfinite(a)]
    return a0, float(np.quantile(aucs, .025)), float(np.quantile(aucs, .975))


def punto_de_ruptura(rho, conf, B=400, seed=0):
    """Punto de ruptura (§8.2): ajusta P(confiable)=σ(a·log ρ̂ + b) (regresión logística) y
    reporta ρ* (cruce 0.5) y la pendiente en unidades de log ρ̂ (transición abrupta ⇒ umbral
    bien definido). Bootstrap CI sobre ρ*."""
    from scipy.optimize import minimize
    rho = np.asarray(rho, float); y = np.asarray(conf, float)
    m = (rho > 0) & np.isfinite(rho)         # descarta ρ̂=0 (celdas vacías ⇒ log −inf)
    xr = np.log(rho[m]); y = y[m]
    mu, sd = xr.mean(), xr.std()
    x = (xr - mu) / sd                       # estandarizado para estabilidad numérica

    def ajustar(xs, ys, x0):
        def f(p):
            z = p[0] * xs + p[1]; s = 1.0 / (1.0 + np.exp(-z))
            nll = float(np.sum(np.logaddexp(0, z) - ys * z))
            return nll, np.array([np.sum((s - ys) * xs), np.sum(s - ys)])
        return minimize(f, x0, jac=True, method="BFGS").x

    a, b = ajustar(x, y, [1.0, 0.0])
    rho_star_std = -b / a
    rng = np.random.default_rng(seed); stars = []
    for _ in range(B):
        s = rng.choice(len(y), len(y), replace=True)
        aa, bb = ajustar(x[s], y[s], [a, b])
        if abs(aa) > 1e-8:
            stars.append(np.exp(mu + sd * (-bb / aa)))
    return {"rho_star": float(np.exp(mu + sd * rho_star_std)),
            "pendiente": float(a / sd),       # pendiente en unidades de log ρ̂
            "ci": (float(np.quantile(stars, .025)), float(np.quantile(stars, .975)))}


def heldout_por_config(df):
    accs = []
    for clave, g in df.groupby(["K", "n", "delta"]):
        train = df.drop(g.index)
        if train["confiable"].nunique() < 2:
            continue
        c, _ = mejor_umbral(train["rho"], train["confiable"])
        accs.append(_metricas(g["rho"], g["confiable"], c)["accuracy"])
    return float(np.mean(accs)), len(accs)


def figura_regla(df, c, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = np.quantile(df["rho"], np.linspace(0, 1, 11))
    centros, probs = [], []
    for i in range(10):
        m = (df["rho"] >= q[i]) & (df["rho"] < q[i + 1] + (i == 9))
        if m.sum() > 0:
            centros.append(np.sqrt(q[i] * q[i + 1])); probs.append(df["confiable"][m].mean())
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(centros, probs, "o-", color="#2ca02c")
    ax.axvline(c, ls="--", color="k", label=f"threshold ρ̂={c:.2f}")
    ax.set_xscale("log"); ax.set_xlabel(r"$\hat\rho$ (per decile)")
    ax.set_ylabel("P(reliable point estimate)")
    ax.set_title("Rule C2: reliability vs $\\hat\\rho$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluación rigurosa de C2 (paper).")
    ap.add_argument("--R", type=int, default=120)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--dir", default="docs/figuras")
    args = ap.parse_args(argv)
    df = correr_pool([2, 3, 4, 5], [500, 1000, 2000, 5000, 10000], [0.4, 0.55, 0.7, 0.85],
                     args.R, args.tau)
    print(f"Pool: {len(df)} instancias, {df['confiable'].mean():.1%} confiables (TV≤{args.tau}).\n")

    print("AUC para predecir confiabilidad (IC bootstrap 95%):")
    for nombre, score in [("ρ̂=σ_min·√Nmin", df["rho"]), ("n", df["n"]),
                          ("1/κ", 1.0 / df["kappa"]), ("−residuo momentos", -df["residuo"])]:
        a, lo, hi = auc_bootstrap(score, df["confiable"])
        print(f"  {nombre:16s}: {a:.3f} [{lo:.3f}, {hi:.3f}]")

    c, j = mejor_umbral(df["rho"], df["confiable"])
    insample = _metricas(df["rho"], df["confiable"], c)["accuracy"]
    ho, ncfg = heldout_por_config(df)
    print(f"\nRegla: confiar si ρ̂ ≥ {c:.3f}  | accuracy in-sample={insample:.3f}  "
          f"held-out por config={ho:.3f} ({ncfg} configs)")
    pr = punto_de_ruptura(df["rho"], df["confiable"])
    print(f"Punto de ruptura (§8.2): ρ* = {pr['rho_star']:.3f} [{pr['ci'][0]:.3f}, {pr['ci'][1]:.3f}]  "
          f"pendiente logística = {pr['pendiente']:.2f} (transición abrupta ⇒ umbral bien definido)")
    os.makedirs(args.dir, exist_ok=True)
    figura_regla(df, c, f"{args.dir}/F4_regla.pdf")
    print(f"Figura F4_regla.pdf escrita en {args.dir}/")
    return df


if __name__ == "__main__":
    main()
