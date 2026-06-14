"""Extensión a non-compliance: estimador de pr(u) (Kawakami et al. 2023, Teorema 1)."""

import numpy as np

from estimadores_po.dgp.kawakami2023 import (
    PR_U,
    DGPKawakami2023,
    _X_de_v_z,
    _Y_de_u_x,
)
from estimadores_po.estimadores.paper.kawakami2023 import (
    EstimadorKawakami2023,
    rho_nc,
)


def test_dgp_marginal_y_logica():
    assert np.allclose(PR_U, 0.25)                    # cada outcome-type = 1/4 (Tabla 1)
    v = np.array([0, 1, 2, 3])                         # never, comply, defiance, always
    assert list(_X_de_v_z(v, np.ones(4, int))) == [0, 1, 0, 1]   # z=1
    assert list(_X_de_v_z(v, np.zeros(4, int))) == [0, 0, 1, 1]  # z=0
    u = np.array([0, 1, 2, 3])                         # doomed, causative, preventive, immune
    assert list(_Y_de_u_x(u, np.ones(4, int))) == [0, 1, 0, 1]   # x=1
    assert list(_Y_de_u_x(u, np.zeros(4, int))) == [0, 0, 1, 1]  # x=0


def test_dgp_observables_validos():
    mu = DGPKawakami2023().muestrear(2000, np.random.default_rng(0))
    for arr in (mu.Z, mu.X, mu.Y):
        assert set(np.unique(arr)).issubset({0, 1})
    assert set(np.unique(mu.W)).issubset({0, 1, 2, 3})
    assert mu.Z.size == 2000


def test_estimador_recupera_pru():
    dgp = DGPKawakami2023()
    est = EstimadorKawakami2023(n_starts=12)
    rng = np.random.default_rng(1)
    mu = dgp.muestrear(8000, rng)
    res = est.estimar(mu.Z, mu.X, mu.Y, mu.W, rng=rng)
    assert res.exito
    assert np.all(res.theta >= -1e-9) and abs(res.theta.sum() - 1.0) < 1e-6
    assert abs(res.theta[1] - 0.25) < 0.06          # pr(u2)=PNS-analog ≈ 0.25
    assert abs((res.theta[1] - res.theta[2])) < 0.08  # pr(u2)-pr(u3) ≈ 0


def test_rho_nc_proxy_fuerte_vs_debil():
    rng = np.random.default_rng(0)
    f = DGPKawakami2023(delta=0.9).muestrear(4000, rng)
    d = DGPKawakami2023(delta=0.4).muestrear(4000, rng)
    rf = rho_nc(f.Z, f.X, f.Y, f.W)
    rd = rho_nc(d.Z, d.X, d.Y, d.W)
    assert rf["kappa"] < rd["kappa"]                 # proxy fuerte mejor condicionado
    assert rf["rho_sig_sqrtnx"] > rd["rho_sig_sqrtnx"]


def test_dgp_kawakami_delta_parametriza_proxy():
    assert np.allclose(np.diag(DGPKawakami2023(delta=0.85).pW), 0.85)
