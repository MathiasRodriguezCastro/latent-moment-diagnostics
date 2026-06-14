"""Aplicación real: el diagnóstico ρ̂ flaggea el caso NSW como no confiable."""

from estimadores_po.experimentos.caso_nsw import diagnostico_nsw


def test_nsw_flaggeado_como_no_confiable():
    d = diagnostico_nsw()
    assert d["kappa_x0"] > 1000          # Condición 6 casi violada (matriz casi singular)
    assert d["rho"] < 0.05               # ρ̂ muy por debajo del umbral de confiabilidad (~0.25)
    assert d["sigmin_x0"] < 0.01
