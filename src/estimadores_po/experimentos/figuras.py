"""Figuras de calidad de paper a partir de results/estudio_colapso.csv.

F1  colapso: TV vs ρ̂ (log-log) — puntos de distinto K/δ caen sobre UNA curva RMSE≈c/ρ̂.
F2  no-colapso: TV vs n (log-log) — n solo NO colapsa (una curva por δ).
F3  fase-diagrama: TV en el plano (n, δ) para un K fijo (mapa de calor).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_RHO = "sigmin*sqrt(Nmin)"   # diagnóstico oráculo ρ0 = σ_min(A)·√(n·m_min,0) (pendiente ≈ −1, R²≈0.92)
_COL = {2: "#1f77b4", 3: "#ff7f0e", 4: "#2ca02c", 5: "#d62728"}


def _ajuste(x, y):
    lx, ly = np.log(x), np.log(y)
    p = np.polyfit(lx, ly, 1)
    return p  # pendiente, intercepto (en log)


def fig_colapso(df, ruta):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for K, g in df.groupby("K"):
        ax.errorbar(g[_RHO], g["tv"], yerr=g["tv_se"], fmt="o", ms=4, alpha=0.75,
                    color=_COL.get(K, "gray"), label=f"K={K} (L={K*K})", capsize=1.5, lw=0.8)
    p = _ajuste(df[_RHO].values, df["tv"].values)
    xs = np.array([df[_RHO].min(), df[_RHO].max()])
    ax.plot(xs, np.exp(p[1]) * xs ** p[0], "k--", lw=1.3,
            label=f"fit: slope={p[0]:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\rho_0 = \sigma_{\min}(A)\,\sqrt{n \cdot m_{\min,0}}$  (oracle)")
    ax.set_ylabel("TV$(\\hat\\theta,\\theta_0)$ (MC mean)")
    ax.set_title("Phase-diagram collapse onto $\\rho_0$")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def fig_no_colapso(df, ruta):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for d, g in df.groupby("delta"):
        g = g.sort_values("n")
        ax.plot(g["n"], g["tv"], "o-", ms=4, alpha=0.8, lw=1.0, label=f"δ={d}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n (sample size)")
    ax.set_ylabel("TV (MC mean)")
    ax.set_title("$n$ alone does NOT collapse (one curve per $\\delta$)")
    ax.legend(fontsize=8, frameon=False, title="(K mixed)")
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def fig_fase(df, ruta, K=4):
    g = df[df["K"] == K].pivot(index="delta", columns="n", values="tv")
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    im = ax.imshow(g.values, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(g.columns))); ax.set_xticklabels(g.columns, rotation=45)
    ax.set_yticks(range(len(g.index))); ax.set_yticklabels(g.index)
    ax.set_xlabel("n"); ax.set_ylabel("δ (proxy strength)")
    ax.set_title(f"TV phase diagram (K={K}): sparsity (n) × identification (δ)")
    fig.colorbar(im, ax=ax, label="TV (MC mean)")
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def _residuos(df, es, eN):
    ly = np.log(df["tv"].values)
    lrho = es * np.log(df["sigmin"].values) + eN * np.log(df["Nmin"].values)
    A = np.vstack([lrho, np.ones(len(df))]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return ly - A @ coef


def fig_residuos(df, ruta):
    # exponentes refinados (regresión bivariada)
    M = np.vstack([np.log(df["sigmin"]), np.log(df["Nmin"]), np.ones(len(df))]).T
    cf, *_ = np.linalg.lstsq(M, np.log(df["tv"]), rcond=None)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    for ax, (es, eN, tit) in zip((a1, a2),
                                 [(1.0, 0.5, "theoretical (σ_min·√N)"),
                                  (-cf[0], -cf[1], f"refined (σ_min^{-cf[0]:.2f}·N^{-cf[1]:.2f})")]):
        r = _residuos(df, es, eN)
        for K, g in df.groupby("K"):
            idx = df.index.isin(g.index)
            ax.scatter(df["delta"][idx], r[idx], s=14, alpha=0.7, color=_COL.get(K), label=f"K={K}")
        ax.axhline(0, color="k", lw=0.7); ax.set_xlabel("δ"); ax.set_title(tit, fontsize=9)
    a1.set_ylabel("residual (log)"); a1.legend(fontsize=7, frameon=False)
    fig.suptitle("Law residuals: the theoretical scalar leaves structure in δ; the refined one does not", fontsize=10)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figuras del paper.")
    ap.add_argument("--csv", default="results/estudio_colapso.csv")
    ap.add_argument("--dir", default="docs/figuras")
    args = ap.parse_args(argv)
    df = pd.read_csv(args.csv)
    os.makedirs(args.dir, exist_ok=True)
    fig_colapso(df, f"{args.dir}/F1_colapso.png")
    fig_no_colapso(df, f"{args.dir}/F2_no_colapso.png")
    fig_fase(df, f"{args.dir}/F3_fase.png")
    fig_residuos(df, f"{args.dir}/F8_residuos.png")
    print(f"Figuras escritas en {args.dir}/: F1_colapso, F2_no_colapso, F3_fase, F8_residuos (.png)")


if __name__ == "__main__":
    main()
