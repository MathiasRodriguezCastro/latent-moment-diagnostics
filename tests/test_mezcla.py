import numpy as np

from estimadores_po.core.mezcla import construir_A, construir_eta, diagnosticos_mezcla


def test_forma_y_columnas_suman_uno():
    J = 4
    A = construir_A(construir_eta(J, 0.9), p=0.5)
    assert A.shape == (4 * J, 4)
    # cada columna (tipo) integra a 1 sobre las celdas observables
    assert np.allclose(A.sum(axis=0), 1.0)
    assert np.all(A >= 0)


def test_proxy_fuerte_rango_pleno():
    A = construir_A(construir_eta(J=4, delta=0.95), p=0.5)
    diag = diagnosticos_mezcla(A)
    assert diag.rango_numerico == 4
    assert diag.sigma_max > 0
    assert np.isfinite(diag.kappa)


def test_proxy_uniforme_rango_deficiente():
    # delta = 1/J -> proxy no informativo -> solo marginales -> rango 3 (< 4)
    J = 4
    A = construir_A(construir_eta(J, delta=1.0 / J), p=0.5)
    diag = diagnosticos_mezcla(A)
    assert diag.rango_numerico < 4


def test_kappa_ponderada_se_reporta():
    A = construir_A(construir_eta(J=4, delta=0.8), p=0.5)
    W = np.ones(A.shape[0])
    diag = diagnosticos_mezcla(A, W=W)
    assert np.isfinite(diag.kappa_ponderada)
    assert diag.valores_singulares.size == 4
