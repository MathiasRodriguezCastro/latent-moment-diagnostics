import pytest

from estimadores_po.core.funcionales import funcionales_binarios, pn, pns, ps

# theta = (pi11, pi10, pi01, pi00)
THETA = [0.1, 0.4, 0.2, 0.3]


def test_pns_lineal():
    assert pns().value(THETA) == pytest.approx(0.4)


def test_pn_ratio():
    # PN = pi10 / (pi10 + pi11) = 0.4 / 0.5
    assert pn().value(THETA) == pytest.approx(0.8, abs=1e-9)


def test_ps_ratio():
    # PS = pi10 / (pi10 + pi00) = 0.4 / 0.7
    assert ps().value(THETA) == pytest.approx(0.4 / 0.7, abs=1e-9)


def test_denominador_cero_no_explota():
    # sin masa en pi10 ni pi11 -> PN ~ 0/eps = 0, no NaN/inf
    val = pn().value([0.0, 0.0, 0.5, 0.5])
    assert val == pytest.approx(0.0, abs=1e-6)


def test_set_titular():
    nombres = [f.name for f in funcionales_binarios()]
    assert nombres == ["PNS", "PN", "PS"]
