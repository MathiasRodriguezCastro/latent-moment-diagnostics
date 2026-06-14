"""Blinda el orden canónico θ=(π11,π10,π01,π00) contra permutaciones silenciosas."""

import numpy as np

from estimadores_po.core.funcionales import pns
from estimadores_po.core.mezcla import construir_A, construir_eta
from estimadores_po.core.tipos import (
    IDX_PI10,
    TIPOS_BINARIOS,
    filas_observables,
)


def test_orden_tipos_fijo():
    assert TIPOS_BINARIOS == ((1, 1), (1, 0), (0, 1), (0, 0))
    assert IDX_PI10 == 1


def test_pns_selecciona_pi10():
    # masa toda en el tipo (1,0): PNS debe valer 1
    theta = np.zeros(4)
    theta[IDX_PI10] = 1.0
    assert pns().value(theta) == 1.0


def test_A_mapea_tipo_10_a_celdas_correctas():
    # Con toda la masa en (1,0): bajo x=1 se observa y1=1; bajo x=0 se observa y0=0.
    J, p = 3, 0.5
    eta = construir_eta(J, delta=0.8)
    A = construir_A(eta, p=p)
    theta = np.zeros(4)
    theta[IDX_PI10] = 1.0
    m = A @ theta
    filas = filas_observables(J)
    for r, (x, y, c) in enumerate(filas):
        esperado_y = 1 if x == 1 else 0  # y1=1, y0=0
        if y == esperado_y:
            assert m[r] > 0
        else:
            assert m[r] == 0.0
    assert abs(m.sum() - 1.0) < 1e-12
