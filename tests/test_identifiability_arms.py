"""Tests for the 5-arm, 5-seed empirical identifiability study."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from foliation_light_unification.identifiability_arms import (
    ARM_NAMES,
    DEFAULT_DIFFEO_A,
    DEFAULT_R_S,
    DEFAULT_SCALE_C,
    DEFAULT_SEEDS,
    build_chart_specs,
    format_summary_table,
    run_identifiability_arms,
)
from foliation_light_unification.world_model_discovery import (
    generate_curved_brane_trajectories,
)


def test_chart_round_trip_and_metric_null_conditions() -> None:
    """Coordinate maps are invertible and preserve the null geodesic condition."""
    r_s = DEFAULT_R_S
    charts = build_chart_specs(diffeo_a=DEFAULT_DIFFEO_A, scale_c=DEFAULT_SCALE_C)
    trajectories = generate_curved_brane_trajectories(
        r_s=r_s, n_trajectories=2, seed=11
    )

    for r_val in (3.0, 6.0, 12.0):
        for chart in charts.values():
            r_c = chart.areal_to_chart_r(r_val, r_s)
            r_back = chart.chart_to_areal_r(r_c, r_s)
            assert math.isclose(r_back, r_val, rel_tol=1e-12)

    iso = charts["isotropic"]
    gp = charts["gullstrand_painleve"]
    for traj in trajectories:
        for pt in traj:
            pt_iso = iso.transform_point(pt, r_s)
            r_bar = pt_iso.r
            psi4 = (1.0 + r_s / (4.0 * r_bar)) ** 4
            f_iso = ((1.0 - r_s / (4.0 * r_bar)) / (1.0 + r_s / (4.0 * r_bar))) ** 2
            ds_iso = f_iso * (pt_iso.t_dot**2) - psi4 * (
                pt_iso.r_dot**2 + (r_bar**2) * (pt_iso.phi_dot**2)
            )
            assert math.isclose(ds_iso, 0.0, abs_tol=1e-10)

            pt_gp = gp.transform_point(pt, r_s)
            f_gp = 1.0 - r_s / pt_gp.r
            ds_gp = (
                f_gp * (pt_gp.t_dot**2)
                - 2.0 * math.sqrt(r_s / pt_gp.r) * pt_gp.t_dot * pt_gp.r_dot
                - pt_gp.r_dot**2
                - (pt_gp.r**2) * (pt_gp.phi_dot**2)
            )
            assert math.isclose(ds_gp, 0.0, abs_tol=1e-10)


def test_chart_validation_errors() -> None:
    """Invalid parameters and out-of-domain radii raise ValueError."""
    with pytest.raises(ValueError, match="diffeo_a"):
        build_chart_specs(diffeo_a=0.0)
    with pytest.raises(ValueError, match="scale_c"):
        build_chart_specs(scale_c=-1.0)

    charts = build_chart_specs()
    with pytest.raises(ValueError, match="r > r_s"):
        charts["isotropic"].areal_to_chart_r(1.0, 1.0)
    with pytest.raises(ValueError, match="r_bar > r_s/4"):
        charts["isotropic"].chart_to_areal_r(0.25, 1.0)
    with pytest.raises(ValueError, match="r_tilde > 0"):
        charts["smooth_diffeo"].chart_to_areal_r(0.0, 1.0)

    trajs = generate_curved_brane_trajectories(
        r_s=1.0, n_trajectories=1, n_steps=1, seed=11
    )
    bad_pt = trajs[0][0]
    with pytest.raises(ValueError, match="GP chart requires"):
        charts["gullstrand_painleve"].transform_point(bad_pt, bad_pt.r)


def test_run_identifiability_arms_5seed_findings() -> None:
    """5-seed paired study distinguishes identifiable vs degenerate invariants."""
    results = run_identifiability_arms()
    assert results["status"] == "derived"
    assert results["summary"]["status"] == "derived"
    assert results["seeds"] == list(DEFAULT_SEEDS)
    assert tuple(results["arms"].keys()) == ARM_NAMES

    arms = results["arms"]

    # areal_r: exact baseline
    areal = arms["areal_r"]
    assert len(areal["per_seed"]) == 5
    assert math.isclose(areal["p_ang_mean"], 2.0, abs_tol=1e-6)
    assert areal["f_max_abs_err_mean"] < 1e-12
    assert areal["energy_rel_std_mean"] < 1e-12
    assert math.isclose(areal["r_s_raw_mean"], 1.0, abs_tol=1e-4)
    assert areal["gauge_orbit_agrees"] is True
    assert areal["scale_degenerate"] is False

    # global_scale: p_ang & mapped f identifiable, absolute r_s degenerate with scale c
    scale = arms["global_scale"]
    assert math.isclose(scale["p_ang_mean"], 2.0, abs_tol=1e-6)
    assert scale["f_max_abs_err_mean"] < 1e-12
    assert scale["energy_rel_std_mean"] < 1e-12
    assert math.isclose(scale["r_s_raw_mean"], DEFAULT_SCALE_C, abs_tol=1e-4)
    assert scale["scale_degenerate"] is True
    assert scale["gauge_orbit_agrees"] is True

    # isotropic: mapped lapse accurate up to O(1/r_bar^3); monomial p_ang shifts
    iso = arms["isotropic"]
    assert iso["lapse_identifiable"] is True
    assert iso["f_max_abs_err_mean"] < 1e-3
    assert iso["energy_rel_std_mean"] < 1e-4
    assert iso["p_ang_mean"] < 1.95
    assert iso["w2_mean"] > 0.3
    assert iso["p_ang_identifiable"] is False
    assert iso["gauge_orbit_agrees"] is True

    # smooth_diffeo: mapped lapse captures qualitative slowdown within truncation; p_ang shifts
    diffeo = arms["smooth_diffeo"]
    assert diffeo["lapse_identifiable"] is True
    assert diffeo["f_max_abs_err_mean"] < 2e-2
    assert diffeo["energy_rel_std_mean"] < 1e-4
    assert diffeo["p_ang_mean"] < 1.85
    assert diffeo["p_ang_identifiable"] is False
    assert diffeo["gauge_orbit_agrees"] is True

    # gullstrand_painleve: p_ang exact, but zero-shift f_theta ansatz fails due to shift g_tr
    gp = arms["gullstrand_painleve"]
    assert math.isclose(gp["p_ang_mean"], 2.0, abs_tol=1e-6)
    assert gp["p_ang_identifiable"] is True
    assert gp["shift_induced_bias"] is True
    assert gp["lapse_identifiable"] is False
    assert gp["pullback_invariants_conserved"] is True
    assert gp["gauge_orbit_agrees"] is False

    agreement = results["summary"]["gauge_orbit_agreement"]
    assert agreement["zero_shift_lapse_maps_to_areal"] is True
    assert agreement["scale_invariant_dimensionless_lapse"] is True
    assert agreement["absolute_scale_identifiable"] is False
    assert agreement["monomial_p_ang_diffeo_invariant"] is False
    assert agreement["zero_shift_ansatz_gp_invariant"] is False
    assert agreement["pullback_invariants_conserved_all_arms"] is True


def test_single_seed_and_summary_table_and_artifact() -> None:
    """Single-seed std is zero, table formats cleanly, and committed JSON matches."""
    single = run_identifiability_arms(seeds=(11,))
    assert single["arms"]["areal_r"]["p_ang_std"] == 0.0

    table = format_summary_table(single)
    assert "status=DERIVED" in table
    for arm_name in ARM_NAMES:
        assert arm_name in table

    artifact_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "identifiability_arms_results.json"
    )
    assert artifact_path.exists()
    saved = json.loads(artifact_path.read_text(encoding="utf-8"))
    fresh = run_identifiability_arms()
    assert saved["status"] == "derived"
    assert saved["seeds"] == fresh["seeds"]
    for arm_name in ARM_NAMES:
        assert math.isclose(
            saved["arms"][arm_name]["p_ang_mean"],
            fresh["arms"][arm_name]["p_ang_mean"],
            rel_tol=1e-12,
        )
        assert math.isclose(
            saved["arms"][arm_name]["f_max_abs_err_mean"],
            fresh["arms"][arm_name]["f_max_abs_err_mean"],
            rel_tol=1e-12,
        )
