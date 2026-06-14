"""CLI: corre la grilla de humo (chica) de M0 y vuelca un CSV reproducible.

Grilla por defecto (reducida, según el diseño):
    n ∈ {500, 2000, 10000},  δ ∈ {0.7, 0.95},  α_DGP ∈ {0.2, 1},  J=4,  K=2,  R=50.

Uso:
    python -m estimadores_po.experimentos.runner --salida results/smoke.csv --R 50 --B 99
"""

from __future__ import annotations

import argparse
import itertools
import os
import time

import pandas as pd

from .config import ConfigExperimento
from .montecarlo import correr_config


def grilla_smoke(R: int, B: int, J: int, seed: int) -> list[ConfigExperimento]:
    ns = [500, 2000, 10000]
    deltas = [0.7, 0.95]
    alphas = [0.2, 1.0]
    cfgs = []
    for n, d, a in itertools.product(ns, deltas, alphas):
        cfgs.append(ConfigExperimento(
            n=n, J=J, delta=d, alpha_dgp=a, K=2, R=R, B=B, seed=seed,
        ))
    return cfgs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Runner Monte Carlo M0 (smoke).")
    ap.add_argument("--salida", default="results/smoke.csv")
    ap.add_argument("--R", type=int, default=50)
    ap.add_argument("--B", type=int, default=99)
    ap.add_argument("--J", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args(argv)

    cfgs = grilla_smoke(args.R, args.B, args.J, args.seed)
    filas = []
    t0 = time.time()
    for i, cfg in enumerate(cfgs, 1):
        ti = time.time()
        filas.extend(correr_config(cfg, hacer_bootstrap=not args.no_bootstrap))
        print(f"[{i}/{len(cfgs)}] {cfg.nombre()}  ({time.time()-ti:.1f}s)")

    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    df.to_csv(args.salida, index=False)
    print(f"\nEscrito {len(df)} filas en {args.salida}  (total {time.time()-t0:.1f}s)")

    # resumen rápido: RMSE de PNS por (n, delta, estimador)
    cols = ["n", "delta", "alpha_dgp", "estimador", "funcional", "rmse", "cobertura", "kappa"]
    pns = df[df["funcional"] == "PNS"][cols]
    print("\nResumen PNS:")
    print(pns.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
