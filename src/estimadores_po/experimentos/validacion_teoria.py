"""Validación numérica de la Proposición (docs/teoria.md).

Confirma que la covarianza asintótica predicha por el delta-method,
    Σ_θ = A⁺ Σ_m (A⁺)ᵀ,   con  A⁺=(AᵀA)⁻¹Aᵀ,  Σ_m = diag(m0) − m0 m0ᵀ,
coincide con la covarianza empírica de √n(θ̂−θ0) del estimador de momentos, y que la cota de
identificación ‖Σ_θ‖ ≤ σ_min(A)⁻² se cumple. Es la verificación empírica del fundamento teórico.
"""

from __future__ import annotations

import argparse

import numpy as np

from ..dgp.abstracto import DGPAbstracto


def sigma_theta_predicha(A, m0):
    Ap = np.linalg.solve(A.T @ A, A.T)           # A⁺ = (AᵀA)⁻¹Aᵀ
    Sigma_m = np.diag(m0) - np.outer(m0, m0)
    return Ap @ Sigma_m @ Ap.T


def validar(L=9, delta=0.7, n=50000, R=600, seed=0):
    dgp = DGPAbstracto(L=L, delta=delta, alpha_dgp=2.0, dgp_seed=3)  # θ0 interior (denso)
    A, theta0, m0 = dgp.A, dgp.theta0, dgp.m0
    Ap = np.linalg.solve(A.T @ A, A.T)
    rng = np.random.default_rng(seed)
    difs = []
    for _ in range(R):
        m_hat = dgp.muestrear(n, rng).m_hat
        th = Ap @ m_hat                          # MoM lineal θ̂_u = A⁺ m̂
        difs.append(np.sqrt(n) * (th - theta0))
    Sigma_emp = np.cov(np.array(difs).T)
    Sigma_pred = sigma_theta_predicha(A, m0)
    err_rel = np.linalg.norm(Sigma_emp - Sigma_pred) / np.linalg.norm(Sigma_pred)
    sigmin = float(np.linalg.svd(A, compute_uv=False)[-1])
    cota_ok = np.linalg.norm(Sigma_pred, 2) <= sigmin ** -2 + 1e-9
    return {"err_rel": float(err_rel), "norm_Sigma": float(np.linalg.norm(Sigma_pred, 2)),
            "cota_sigmin": sigmin ** -2, "cota_ok": bool(cota_ok)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validación numérica de la teoría.")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--R", type=int, default=600)
    args = ap.parse_args(argv)
    for delta in (0.5, 0.7, 0.9):
        d = validar(delta=delta, n=args.n, R=args.R)
        print(f"δ={delta}: error relativo Σ_emp vs Σ_pred = {d['err_rel']:.3f}  | "
              f"‖Σ_pred‖={d['norm_Sigma']:.1f} ≤ σ_min⁻²={d['cota_sigmin']:.1f} ({'OK' if d['cota_ok'] else 'FALLA'})")
    print("\n(error relativo chico ⇒ la covarianza asintótica predicha por la teoría es correcta)")


if __name__ == "__main__":
    main()
