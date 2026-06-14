"""Robustez del escalar ρ̂ (material de soporte para el paper).

Dos preguntas que un revisor Q1 pediría:

(A) ¿El diagnóstico COMPUTABLE ρ̂=σ_min(A)·√(n·m̂_min) (mínimo empírico) colapsa igual que
    el POBLACIONAL ρ0=σ_min(A)·√(n·m_min,0) (mínimo poblacional, disponible sólo por diseño)?
    Si ρ̂ mantiene el colapso y el ranking/AUC, el diagnóstico de datos sirve, no sólo el oráculo.

(B) ¿La ley de colapso depende de la familia de A muy estructurada (celda preferida + uniforme)?
    Se reevalúa con (i) A columna-estocástica ALEATORIA con espectro controlado por δ y (ii)
    A SOBREIDENTIFICADA (q>L). Si el colapso persiste, no es un artefacto de la familia.

Reutiliza ajuste_loglog y el estimador CLS del estudio principal.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from ..estimadores.cls import EstimadorCLS
from .estudio_colapso import ajuste_loglog


def _auc(score, label):
    score = np.asarray(score, float); label = np.asarray(label, bool)
    pos = score[label]; neg = score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # AUC = P(score_pos > score_neg) por conteo de pares (Mann-Whitney)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float); ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[label].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---------- construcción de A ----------

def A_estructurada(L, q, delta, rng=None):
    """Mezcla del Apéndice B: celda preferida con masa δ, resto uniforme."""
    off = (1.0 - delta) / (q - 1) if q > 1 else 0.0
    A = np.full((q, L), off)
    for l in range(L):
        A[l % q, l] = delta
    return A


def A_aleatoria(L, q, delta, rng):
    """A columna-estocástica ALEATORIA con espectro controlado por δ:
    cada columna = δ·Dirichlet(1_q) + (1−δ)·uniforme. δ→0 ⇒ columnas→uniforme (singular);
    δ→1 ⇒ columnas aleatorias picudas (bien condicionada). Sin estructura de celda preferida."""
    unif = np.full(q, 1.0 / q)
    cols = [delta * rng.dirichlet(np.ones(q)) + (1.0 - delta) * unif for _ in range(L)]
    return np.column_stack(cols)


# ---------- barrido genérico ----------

def correr(construir_A, Ks, ns, deltas, R, seed=0, q_factor=1):
    """Devuelve un DataFrame con, por config, TV medio + ρ0 y ρ̂ (medianas) y etiqueta confiable."""
    est = EstimadorCLS(backend="slsqp")
    filas = []
    for K in Ks:
        L = K * K
        q = max(L * q_factor, L)
        for n in ns:
            for delta in deltas:
                rng = np.random.default_rng((seed, K, n, int(delta * 100)))
                A = construir_A(L, q, delta, rng)
                sv = np.linalg.svd(A, compute_uv=False)
                sigmin = float(sv[-1])
                theta0 = rng.dirichlet(np.ones(L))
                m0 = A @ theta0
                rho0 = sigmin * np.sqrt(n * float(m0.min()))
                tvs, rhohats = [], []
                for _ in range(R):
                    obs = rng.choice(q, size=n, p=m0)
                    m_hat = np.bincount(obs, minlength=q).astype(float) / n
                    th = est.fit(m_hat, A).theta
                    tvs.append(0.5 * np.abs(th - theta0).sum())
                    rhohats.append(sigmin * np.sqrt(n * float(m_hat.min())))
                filas.append({
                    "K": K, "L": L, "q": q, "n": n, "delta": delta, "sigmin": sigmin,
                    "rho0": rho0, "rhohat": float(np.median(rhohats)),
                    "tv": float(np.mean(tvs)),
                })
    return pd.DataFrame(filas)


def correr_instancias(construir_A, Ks, ns, deltas, R, tau=0.05, seed=0, q_factor=1):
    """Pool a nivel de INSTANCIA (una fila por réplica): para AUC de ρ0 vs ρ̂."""
    est = EstimadorCLS(backend="slsqp")
    filas = []
    for K in Ks:
        L = K * K
        q = max(L * q_factor, L)
        for n in ns:
            for delta in deltas:
                rng = np.random.default_rng((seed, K, n, int(delta * 100)))
                A = construir_A(L, q, delta, rng)
                sigmin = float(np.linalg.svd(A, compute_uv=False)[-1])
                theta0 = rng.dirichlet(np.ones(L))
                m0 = A @ theta0
                rho0 = sigmin * np.sqrt(n * float(m0.min()))
                for _ in range(R):
                    obs = rng.choice(q, size=n, p=m0)
                    m_hat = np.bincount(obs, minlength=q).astype(float) / n
                    th = est.fit(m_hat, A).theta
                    tv = 0.5 * np.abs(th - theta0).sum()
                    filas.append({
                        "rho0": rho0,
                        "rhohat": sigmin * np.sqrt(n * float(m_hat.min())),
                        "confiable": bool(tv <= tau),
                    })
    return pd.DataFrame(filas)


def _fit(df, col):
    p, r = ajuste_loglog(df[col].values, df["tv"].values)
    return p, r


def main(argv=None):
    ap = argparse.ArgumentParser(description="Robustez de ρ̂ (ρ0 vs ρ̂; A aleatoria/sobreidentificada).")
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--salida", default="results/frozen/robustez_rho.csv")
    args = ap.parse_args(argv)
    Ks = [2, 3, 4, 5]
    ns = [500, 1000, 2000, 5000, 10000]
    deltas = [0.40, 0.55, 0.70, 0.85]
    frozen = []

    print("=== (A) ρ0 (poblacional) vs ρ̂ (empírico) — A estructurada (oráculo) ===")
    df = correr(A_estructurada, Ks, ns, deltas, args.R, args.seed)
    df["familia"] = "estructurada_qL"; frozen.append(df)
    for col, name in [("rho0", "ρ0 = σ_min·√(n·m_min,0)"), ("rhohat", "ρ̂ = σ_min·√(n·m̂_min)")]:
        p, r = _fit(df, col)
        print(f"  {name:28s}: pendiente={p:+.3f}  R²={r:.3f}")
    sp = df[["rho0", "rhohat"]].corr(method="spearman").iloc[0, 1]
    print(f"  Spearman(ρ0, ρ̂) entre configs = {sp:.3f}")
    pool = correr_instancias(A_estructurada, Ks, ns, deltas, max(args.R // 2, 30), seed=args.seed)
    print(f"  AUC confiabilidad (instancia): ρ0={_auc(pool['rho0'], pool['confiable']):.3f}  "
          f"ρ̂={_auc(pool['rhohat'], pool['confiable']):.3f}  "
          f"(pool {len(pool)}, {pool['confiable'].mean():.0%} confiables)")

    print("\n=== (B) Colapso con A menos estructurada ===")
    dfa = correr(A_aleatoria, Ks, ns, deltas, args.R, args.seed)
    dfa["familia"] = "aleatoria_qL"; frozen.append(dfa)
    p, r = _fit(dfa, "rhohat"); print(f"  A ALEATORIA (q=L):        ρ̂ pendiente={p:+.3f}  R²={r:.3f}")
    p0, r0 = _fit(dfa, "rho0");  print(f"  A ALEATORIA (q=L):        ρ0 pendiente={p0:+.3f}  R²={r0:.3f}")
    dfo = correr(A_aleatoria, Ks, ns, deltas, args.R, args.seed, q_factor=2)
    dfo["familia"] = "aleatoria_q2L"; frozen.append(dfo)
    p, r = _fit(dfo, "rhohat"); print(f"  A SOBREIDENT. (q=2L):     ρ̂ pendiente={p:+.3f}  R²={r:.3f}")
    dfe = correr(A_estructurada, Ks, ns, deltas, args.R, args.seed, q_factor=2)
    dfe["familia"] = "estructurada_q2L"; frozen.append(dfe)
    p, r = _fit(dfe, "rhohat"); print(f"  ESTRUCT. SOBREIDENT.(q=2L): ρ̂ pendiente={p:+.3f}  R²={r:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    pd.concat(frozen, ignore_index=True).to_csv(args.salida, index=False)
    print(f"\n[CSV congelado: {args.salida}]")


if __name__ == "__main__":
    main()
