"""Tests for 1-loop Hořava–Lifshitz RG flow, validation gate, and khronon bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from foliation_light_unification import hl_rg_flow


def test_validation_gate_published_fixed_points() -> None:
    """Validation gate reproduces arXiv:2110.14688 Tables 1-2 and arXiv:1706.06809 Eq. (18)."""
    gate = hl_rg_flow.validate_published_fixed_points()
    assert gate["passed"] is True
    assert len(gate["3p1_finite_fps"]) == 4
    assert len(gate["3p1_lambda_inf_fps"]) == 8

    for fp in gate["3p1_finite_fps"]:
        assert fp["max_rel_coord_diff"] < 1e-3
        assert fp["bg_rel_diff"] < 1e-3
        assert fp["refined"]["lam"] < 1.0 / 3.0
        assert fp["refined"]["beta_gcal_over_gcal2"] < 0.0
        assert fp["uv_attractive_along_lam"] is False
        assert fp["n_uv_attractive_directions"] >= 1

    fp21 = gate["2p1_fp"]
    assert math.isclose(fp21["lam_star"], 15.0 / 14.0, rel_tol=1e-12)
    assert math.isclose(fp21["d_beta_lam_d_lam"], -7.0 / (8.0 * math.pi), rel_tol=1e-8)
    assert math.isclose(fp21["beta_gcal_over_gcal2"], -1.0 / math.pi, rel_tol=1e-12)


def test_lambda_inf_asymptotic_consistency() -> None:
    """Exact lambda -> inf beta-functions match large-lambda finite evaluation."""
    gcal, us, v1, v2, v3 = 1.0, 2.0, 1.0, -1.0, 1.0
    b_large = hl_rg_flow.eval_3p1_betas(1.0e6, gcal, us, v1, v2, v3)
    bg_inf, bus_inf, bv1_inf, bv2_inf, bv3_inf = hl_rg_flow.eval_3p1_betas_lambda_inf(
        gcal, us, v1, v2, v3
    )
    assert math.isclose(b_large.beta_gcal, bg_inf, rel_tol=1e-4)
    assert math.isclose(b_large.beta_us, bus_inf, rel_tol=1e-4)
    assert math.isclose(b_large.beta_v1, bv1_inf, rel_tol=1e-4)
    assert math.isclose(b_large.beta_v2, bv2_inf, rel_tol=1e-4)
    assert math.isclose(b_large.beta_v3, bv3_inf, rel_tol=1e-4)


def test_d_beta_lam_d_lam_matches_finite_diff_and_pole_sign() -> None:
    """Analytical d(beta_lam)/d(lam) matches finite differences and is negative near lam=1."""
    for lam in (0.18, 0.28, 1.0 + 1e-2, 1.0 - 1e-2, 1.5):
        gcal, us = 0.05, 3.0
        eps = 1e-7
        bp = hl_rg_flow.eval_3p1_betas(lam + eps, gcal, us, 0.0, 0.0, 0.0).beta_lam
        bm = hl_rg_flow.eval_3p1_betas(lam - eps, gcal, us, 0.0, 0.0, 0.0).beta_lam
        fd = (bp - bm) / (2.0 * eps)
        exact = hl_rg_flow.d_beta_lam_d_lam_3p1(lam, gcal, us)
        assert math.isclose(exact, fd, rel_tol=1e-6)

    ir_stab = hl_rg_flow.arm_ir_lambda_stability()
    assert ir_stab["all_d_beta_lam_d_lam_negative_above_1"] is True
    assert ir_stab["all_d_beta_lam_d_lam_negative_below_1"] is True
    assert ir_stab["all_beta_lam_positive_above_1"] is True
    assert ir_stab["lam_1_attracts_smoothly_in_ir"] is False


def test_khronon_positivity_and_phenomenology_consistency() -> None:
    """Khronon c_s^2 > 0 holds iff (lam > 1 or lam < 1/3) for 0 < alpha < 2, beta < 1."""
    for alpha in (1e-8, 0.1, 1.0, 1.9):
        for lam in (-0.5, 0.2, 1.0001, 1.5):
            cs2_repo = ((2.0 - alpha) / alpha) * ((1.0 - lam) / (1.0 - 3.0 * lam))
            cs2_fn = hl_rg_flow.khronon_sound_speed_sq(lam, alpha, beta=0.0)
            assert math.isclose(cs2_fn, cs2_repo, rel_tol=1e-12)
            assert cs2_fn > 0.0

        for lam_bad in (0.4, 0.7, 0.99):
            assert hl_rg_flow.khronon_sound_speed_sq(lam_bad, alpha, beta=0.0) < 0.0

    pheno = hl_rg_flow.arm_khronon_phenomenology()
    assert pheno["n_allowed_direct"] > 0
    assert pheno["n_allowed_with_cherenkov_and_msc"] > 0
    assert pheno["all_allowed_c_s_sq_positive"] is True
    assert pheno["direct_bounds"]["c_s_sq_min"] > 0.0
    assert pheno["with_cherenkov_and_msc_gt_1mev"]["c_s_sq_min"] >= 1.0


def test_trajectory_integration_ir_and_2p1() -> None:
    """Integrating from FP1 toward IR loses perturbativity below lam=1/3; lam>1 hits pole."""
    fp1 = hl_rg_flow.PUBLISHED_3P1_FINITE_FPS[0]
    y0_fp1 = np.array([fp1.lam, 0.05, fp1.us, fp1.v1, fp1.v2, fp1.v3], dtype=float)
    traj_fp1 = hl_rg_flow.integrate_3p1_to_ir(y0_fp1, s_max=500.0, method="LSODA")
    assert traj_fp1["success"] is True
    assert traj_fp1["lam_end"] < 1.0 / 3.0
    assert any(ev["event"] == "G>=1.0" for ev in traj_fp1["triggered_events"])

    y0_gt1 = np.array([1.05, 0.05, 1.0, 0.5, -2.5, 3.0], dtype=float)
    traj_gt1 = hl_rg_flow.integrate_3p1_to_ir(y0_gt1, s_max=200.0, method="LSODA")
    assert traj_gt1["success"] is True
    assert any(ev["event"] == "lam->1" for ev in traj_gt1["triggered_events"])

    # (2+1)D validation + invalid domain check
    with pytest.raises(ValueError, match="unitary domain"):
        hl_rg_flow.eval_2p1_betas(0.75, 0.1)


def test_run_rg_arms_complete() -> None:
    """Full run_rg_arms() executes cleanly and includes all expected arms."""
    out = hl_rg_flow.run_rg_arms()
    assert out["validation_gate"]["passed"] is True
    assert set(out["arms"].keys()) == {
        "toy_power_law",
        "projectable_3p1_published",
        "ir_lambda_stability",
        "khronon_phenomenology",
        "projectable_2p1_published",
    }
    assert out["arms"]["toy_power_law"]["baseline_only"] is True
    assert (
        out["arms"]["projectable_3p1_published"]["summary"][
            "any_finite_fp_reaches_lam_1"
        ]
        is False
    )
