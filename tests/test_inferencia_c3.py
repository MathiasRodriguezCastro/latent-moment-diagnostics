"""C3: inferencia robusta (bootstrap vs subsampling vs bayes)."""

import numpy as np

from estimadores_po.dgp.shingaki2021 import DGPShingaki2021
from estimadores_po.estimadores.paper.shingaki2021 import (
    EstimadorShingaki2021,
    estimar_desde_probs,
)
from estimadores_po.experimentos.inferencia_c3 import (
    ci_bayes,
    ci_bootstrap,
    ci_subsampling,
)


def test_estimar_desde_probs_coincide_con_crudo():
    est = EstimadorShingaki2021()
    rng = np.random.default_rng(0)
    mu = DGPShingaki2021(delta=0.8).muestrear(4000, rng)
    u_raw = est.estimar(mu.X, mu.Y, mu.Z, mu.W).theta
    idx = mu.X * 32 + mu.Y * 16 + mu.Z * 4 + mu.W
    p = np.bincount(idx, minlength=64).astype(float) / mu.n
    assert np.allclose(u_raw, estimar_desde_probs(p), atol=1e-9)


def test_intervalos_finitos_y_ordenados():
    est = EstimadorShingaki2021()
    rng = np.random.default_rng(1)
    mu = DGPShingaki2021(delta=0.9).muestrear(3000, rng)
    for ci in (ci_bootstrap(mu, est, 40, rng),
               ci_subsampling(mu, est, 40, rng),
               ci_bayes(mu, 60, rng)):
        lo, hi = ci
        assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi


def test_bayes_mas_ancho_con_proxy_debil():
    rng = np.random.default_rng(2)
    fuerte = DGPShingaki2021(delta=0.9).muestrear(3000, rng)
    debil = DGPShingaki2021(delta=0.3).muestrear(3000, rng)
    lo_f, hi_f = ci_bayes(fuerte, 120, rng)
    lo_d, hi_d = ci_bayes(debil, 120, rng)
    # proxy débil (no identificado) ⇒ IC creíble mucho más ancho (diagnóstico honesto)
    assert (hi_d - lo_d) > 2 * (hi_f - lo_f)
