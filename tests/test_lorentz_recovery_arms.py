"""Tests for Lorentz-recovery rescue arms and literature source validations."""

from __future__ import annotations

import math

import pytest

from foliation_light_unification import lorentz_recovery_arms


def test_emergent_lorentz_matter_validation_and_efolds() -> None:
    """Validates arXiv:0906.3477 benchmarks and confirms >10^34 e-folds requirement."""
    res = lorentz_recovery_arms.arm_emergent_lorentz_matter()
    assert res["source_validation"]["passed"] is True
    assert res["natural_emergence"] is False

    # Physical Planck-to-electron hierarchy (51.5 e-folds) gives O(1) suppression only
    ratio_me = res["suppression_over_physical_hierarchies"]["alpha_0.1"][
        "ratio_pl_to_me_52efolds"
    ]
    assert 0.3 < ratio_me < 0.7

    # Suppressing O(1) -> LHAASO / Fermi bounds requires astronomically many e-folds
    n_lhaaso = res["required_efolds_from_delta_c_1"]["alpha_0.1"][
        "lhaaso_grb221009a_n1"
    ]
    n_fermi = res["required_efolds_from_delta_c_1"]["alpha_0.1"][
        "fermi_lat_grb090510_n1"
    ]
    assert n_lhaaso > 1.0e34
    assert n_fermi > 1.0e39

    with pytest.raises(ValueError, match="alpha_0"):
        lorentz_recovery_arms.ir_yukawa_delta_c_ratio(-0.1, 10.0)


def test_susy_suppression_validation_and_bounds() -> None:
    """Validates arXiv:hep-ph/0404271 & 1109.4495 scaling and khronon obstruction."""
    res = lorentz_recovery_arms.arm_susy_suppression()
    assert res["source_validation"]["passed"] is True
    assert res["protects_matter_sector"] is True
    assert res["protects_hl_khronon_gravity"] is False

    # Coleman-Glashow bound |delta c| < 1e-22 requires m_SUSY / M_* < 1e-11
    assert math.isclose(
        res["max_m_susy_over_m_star_by_bound"]["coleman_glashow_matter"],
        1.0e-11,
        rel_tol=1e-12,
    )
    # TeV SUSY at M_* = 1e15 GeV passes all bounds (delta c = 1e-24)
    tev_15 = [
        s
        for s in res["sample_scenarios"]
        if s["m_susy_gev"] == 1.0e3 and s["m_star_gev"] == 1.0e15
    ][0]
    assert math.isclose(tev_15["predicted_delta_c"], 1.0e-24, rel_tol=1e-12)
    assert tev_15["passes_coleman_glashow"] is True


def test_strong_coupling_scale_validation_and_obstruction() -> None:
    """Validates arXiv:0912.0550 scales and confirms no perturbative lambda -> 1 limit."""
    res = lorentz_recovery_arms.arm_strong_coupling_scale()
    val = res["source_validation"]
    assert val["passed"] is True
    assert res["perturbative_ir_recovery_possible"] is False

    # Non-projectable Lambda_SC at alpha = 4e-7 is ~1.54e15 GeV
    assert 1.0e15 < val["nonproj_lambda_at_alpha_4e7_gev"] < 2.0e15
    # Projectable HL upper bound is ~2e-13 eV, >11 orders below 0.1 eV Newton bound
    assert val["proj_ruled_out_orders_of_magnitude"] > 11.0


def test_run_lorentz_recovery_arms_complete() -> None:
    """All three rescue arms run and return expected summary structure."""
    out = lorentz_recovery_arms.run_lorentz_recovery_arms()
    assert set(out["arms"].keys()) == {
        "emergent_lorentz_matter",
        "susy_suppression",
        "strong_coupling_scale",
    }
    assert "overall_ir_lorentz_recovery" in out
