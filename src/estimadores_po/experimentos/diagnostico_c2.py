"""Entregable C2: regla diagnóstica accionable a partir del escalar ρ̂.

C1 mostró que ρ̂ = σ_min(P̂x)·√n_x colapsa el fase-diagrama. C2 lo convierte en una REGLA
que un practicante computa sobre UN SOLO dataset:

    calcular ρ̂ de los datos; si ρ̂ ≥ c ⇒ confiar en la estimación puntual de PNS;
    si ρ̂ < c ⇒ NO confiar: retroceder a bounds / inferencia robusta (C3).

Validación honesta a NIVEL DE INSTANCIA (no de configuración): se arma un pool de pares
(ρ̂_i, |PNS_i − verdad|) sobre muchas réplicas y configuraciones; la etiqueta es
confiable_i = |error_i| ≤ τ. Se mide (a) el AUC de ρ̂ para predecir confiabilidad —comparado
con n, κ y σ_min solos—, (b) el mejor umbral c (Youden J), y (c) la generalización held-out
por configuración (entrenar c en otras configs, evaluar en la config retenida). Así la regla
no se evalúa sobre los mismos datos con los que se eligió c.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..dgp.shingaki2021 import DGPShingaki2021
from ..estimadores.paper.shingaki2021 import EstimadorShingaki2021, rho_caso2

_RHO = "rho_sig_sqrtnx"   # el escalar ganador de C1
VERDAD_PNS = 0.25


def correr_pool(ns, deltas, R: int, seed: int = 0) -> pd.DataFrame:
    """Pool por instancia: una fila por (config, réplica) con ρ̂ y el error puntual."""
    est = EstimadorShingaki2021()
    filas = []
    for n in ns:
        for delta in deltas:
            dgp = DGPShingaki2021(delta=delta)
            rng = np.random.default_rng((seed, n, int(delta * 1000)))
            for _ in range(R):
                mu = dgp.muestrear(n, rng)
                res = est.estimar(mu.X, mu.Y, mu.Z, mu.W)
                d = rho_caso2(mu.X, mu.Y, mu.Z, mu.W)
                if not res.exito or not d.get("valido"):
                    continue
                filas.append({
                    "n": n, "delta": delta,
                    "rho": d[_RHO], "kappa": d["kappa_Px"],
                    "sigmin": d["sigmin_Px"], "nmin_x": d["nmin_x"],
                    "pns_hat": res.theta[1],
                    "abs_err": abs(res.theta[1] - VERDAD_PNS),
                })
    return pd.DataFrame(filas)


def auc(score, label) -> float:
    """Área bajo ROC = P(score_confiable > score_no_confiable) (Mann–Whitney)."""
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def mejor_umbral(rho, label):
    """Umbral c sobre ρ̂ (regla: confiable si ρ̂≥c) que maximiza Youden J = TPR − FPR."""
    rho = np.asarray(rho, float)
    label = np.asarray(label, bool)
    cands = np.unique(rho)
    mid = (cands[:-1] + cands[1:]) / 2 if cands.size > 1 else cands
    mejor_c, mejor_j = cands[0], -np.inf
    P, N = label.sum(), (~label).sum()
    for c in mid:
        pred = rho >= c
        tpr = (pred & label).sum() / P if P else 0.0
        fpr = (pred & ~label).sum() / N if N else 0.0
        j = tpr - fpr
        if j > mejor_j:
            mejor_j, mejor_c = j, c
    return float(mejor_c), float(mejor_j)


def _metricas(rho, label, c):
    rho = np.asarray(rho, float); label = np.asarray(label, bool)
    pred = rho >= c
    tp = (pred & label).sum(); fp = (pred & ~label).sum()
    tn = (~pred & ~label).sum(); fn = (~pred & label).sum()
    acc = (tp + tn) / len(label)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    return {"accuracy": float(acc), "precision": float(prec), "recall": float(rec)}


def validar_heldout(df: pd.DataFrame, tau: float) -> dict:
    """Held-out por configuración: c se ajusta en las demás configs y se evalúa en la retenida."""
    df = df.copy()
    df["confiable"] = df["abs_err"] <= tau
    configs = df.groupby(["n", "delta"]).indices
    accs = []
    for clave, idx in configs.items():
        held = df.iloc[idx]
        train = df.drop(df.index[idx])
        if train["confiable"].nunique() < 2 or held.empty:
            continue
        c, _ = mejor_umbral(train["rho"], train["confiable"])
        accs.append(_metricas(held["rho"], held["confiable"], c)["accuracy"])
    return {"accuracy_heldout_media": float(np.mean(accs)) if accs else float("nan"),
            "n_configs": len(accs)}


def diagnosticar(X, Y, Z, W, c: float) -> dict:
    """Practicante-facing: ρ̂ de los datos + veredicto + estimación puntual de PNS."""
    d = rho_caso2(X, Y, Z, W)
    if not d.get("valido"):
        return {"veredicto": "INVALIDO", "motivo": "celda X casi vacía"}
    rho = d[_RHO]
    res = EstimadorShingaki2021().estimar(X, Y, Z, W)
    confiable = rho >= c
    return {
        "rho": float(rho), "umbral_c": float(c), "confiable": bool(confiable),
        "veredicto": ("CONFIABLE: usar PNS puntual" if confiable
                      else "NO CONFIABLE: retroceder a bounds / inferencia robusta (C3)"),
        "pns_puntual": float(res.theta[1]),
        "kappa_Px": float(d["kappa_Px"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="C2: regla diagnóstica sobre ρ̂.")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    ns = [300, 800, 2000, 5000, 12000]
    deltas = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    df = correr_pool(ns, deltas, args.R, args.seed)
    df["confiable"] = df["abs_err"] <= args.tau
    print(f"Pool: {len(df)} instancias, {df['confiable'].mean():.1%} confiables (|error|≤{args.tau}).\n")

    print("AUC para predecir confiabilidad (mayor = mejor; ρ̂ debería ganar):")
    for nombre, col, signo in [("ρ̂=σ_min·√n_x", "rho", 1), ("σ_min(P̂x)", "sigmin", 1),
                               ("n", "n", 1), ("−κ(P̂x)", "kappa", -1)]:
        print(f"  {nombre:16s}: {auc(signo * df[col], df['confiable']):.3f}")

    c, j = mejor_umbral(df["rho"], df["confiable"])
    met = _metricas(df["rho"], df["confiable"], c)
    print(f"\nRegla: confiar si ρ̂ ≥ {c:.3f}  (Youden J={j:.2f})")
    print(f"  in-sample: accuracy={met['accuracy']:.3f} precision={met['precision']:.3f} recall={met['recall']:.3f}")
    ho = validar_heldout(df, args.tau)
    print(f"  held-out por config: accuracy media={ho['accuracy_heldout_media']:.3f} ({ho['n_configs']} configs)")

    for tau in (0.05, 0.07, 0.10):
        d2 = df.copy(); d2["confiable"] = d2["abs_err"] <= tau
        print(f"  sensibilidad τ={tau}: AUC(ρ̂)={auc(d2['rho'], d2['confiable']):.3f}")
    return df


if __name__ == "__main__":
    main()
