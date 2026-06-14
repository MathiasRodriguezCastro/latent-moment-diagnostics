import numpy as np
import pytest

from estimadores_po.core.simplex import (
    es_simplex,
    muestrear_dirichlet,
    proyectar_simplex,
    validar_simplex,
    violacion_simplex,
)


def test_proyeccion_devuelve_simplex():
    v = np.array([3.0, -1.0, 0.5, 2.0])
    w = proyectar_simplex(v)
    assert es_simplex(w)
    assert np.all(w >= -1e-12)
    assert abs(w.sum() - 1.0) < 1e-12


def test_proyeccion_es_identidad_en_simplex():
    p = np.array([0.1, 0.4, 0.2, 0.3])
    assert np.allclose(proyectar_simplex(p), p, atol=1e-12)


def test_validar_y_violacion():
    assert violacion_simplex([0.25, 0.25, 0.25, 0.25]) == pytest.approx(0.0)
    assert violacion_simplex([0.5, 0.5, 0.5, 0.0]) > 0
    with pytest.raises(ValueError):
        validar_simplex(np.array([0.5, 0.6, 0.0, 0.0]))


def test_dirichlet_en_simplex():
    rng = np.random.default_rng(0)
    th = muestrear_dirichlet(rng, 0.5, 16)
    assert th.size == 16
    assert es_simplex(th)
