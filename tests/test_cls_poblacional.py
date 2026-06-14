"""Prueba dura del solver, SIN ruido muestral: m = A·θ0 ⇒ CLS recupera θ0 (A rango pleno)."""

import numpy as np

from estimadores_po.core.mezcla import construir_A, construir_eta, diagnosticos_mezcla
from estimadores_po.estimadores.auglag import EstimadorAugLag
from estimadores_po.estimadores.cls import EstimadorCLS

THETA0 = np.array([0.4, 0.3, 0.2, 0.1])  # (pi11, pi10, pi01, pi00)


def _A_full_rank():
    A = construir_A(construir_eta(J=4, delta=0.9), p=0.5)
    assert diagnosticos_mezcla(A).rango_numerico == 4
    return A


def test_cls_cvxpy_recupera_theta0():
    A = _A_full_rank()
    m = A @ THETA0
    res = EstimadorCLS(backend="cvxpy").fit(m, A)
    assert res.exito
    assert np.allclose(res.theta, THETA0, atol=1e-4)
    assert abs(res.theta.sum() - 1.0) < 1e-6
    assert np.all(res.theta >= -1e-7)


def test_cls_slsqp_coincide_con_cvxpy():
    A = _A_full_rank()
    m = A @ THETA0
    th = EstimadorCLS(backend="slsqp").fit(m, A).theta
    assert np.allclose(th, THETA0, atol=1e-4)


def test_auglag_coincide_con_cls_en_caso_facil():
    # si AugLag discrepa de CLS en un caso fácil, hay que revisar AugLag (ver plan)
    A = _A_full_rank()
    m = A @ THETA0
    th = EstimadorAugLag().fit(m, A).theta
    assert np.allclose(th, THETA0, atol=1e-3)
