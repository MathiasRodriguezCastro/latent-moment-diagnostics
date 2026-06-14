"""Validación numérica de la Proposición (docs/teoria.md)."""

from estimadores_po.experimentos.validacion_teoria import validar


def test_covarianza_predicha_coincide_y_cota():
    for delta in (0.6, 0.85):
        d = validar(L=9, delta=delta, n=20000, R=300, seed=1)
        assert d["err_rel"] < 0.3        # Σ_emp ≈ Σ_pred (resto = ruido MC de la cov)
        assert d["cota_ok"]              # ‖Σ_θ‖ ≤ σ_min(A)⁻²
