"""Verification script for 11D Foliation-Preserving Unification.

Each check emits an explicit claim-status tag from ``claim_ledger.py``:
``[FORMAL]``, ``[DERIVED]``, ``[ASSUMPTION]``, ``[OBSERVATIONAL]``, or
``[CONJECTURE]``.
"""

from __future__ import annotations

import math

from foliation_light_unification import (
    hl_rg_flow,
    identifiability_arms,
    lorentz_recovery_arms,
    world_model_discovery,
)
from foliation_light_unification.claim_ledger import format_claim_line

C_LIGHT = 299_792_458.0  # m / s
G_NEWTON = 6.67430e-11  # m^3 / (kg * s^2)
M_SUN = 1.98847e30  # kg
R_SUN = 6.957e8  # m
AU_M = 1.495_978_707e11  # m


def verify_theorem1_orbifold_anomalies() -> None:
    """Theorem 1: SM chiral anomaly cancellation on K_7/Z_2 fixed planes."""
    fermions = [
        ("Q_L", 3, 2, 1.0 / 6.0),
        ("u_R^c", 3, 1, -2.0 / 3.0),
        ("d_R^c", 3, 1, 1.0 / 3.0),
        ("L_L", 1, 2, -0.5),
        ("e_R^c", 1, 1, 1.0),
    ]
    anom_grav = sum(nc * nw * y for _, nc, nw, y in fermions)
    anom_u1_cubed = sum(nc * nw * (y**3) for _, nc, nw, y in fermions)
    anom_su2_u1 = sum(nc * 0.5 * y for _, nc, nw, y in fermions if nw == 2)
    anom_su3_u1 = sum(nw * 0.5 * y for _, nc, nw, y in fermions if nc == 3)
    n_doublets = sum(nc for _, nc, nw, _ in fermions if nw == 2)

    assert math.isclose(anom_grav, 0.0, abs_tol=1e-14)
    assert math.isclose(anom_u1_cubed, 0.0, abs_tol=1e-14)
    assert math.isclose(anom_su2_u1, 0.0, abs_tol=1e-14)
    assert math.isclose(anom_su3_u1, 0.0, abs_tol=1e-14)
    assert n_doublets == 4 and n_doublets % 2 == 0

    print(
        format_claim_line(
            "unif11d.t1.sm_anomaly_cancellation",
            detail="4 gauge/grav anomaly sums=0",
        )
    )
    print(
        format_claim_line(
            "unif11d.t1.witten_su2_even",
            detail=f"SU(2) doublets={n_doublets}",
        )
    )
    print(format_claim_line("unif11d.t1.orbifold_cs_inflow"))


def verify_theorem2_hl_rg_flow() -> None:
    """Theorem 2: Khronon stability, 1-loop HL RG arms, and Lorentz-recovery rescue arms."""
    for alpha in [0.1, 0.5, 1.5]:
        for lam in [1.1, 2.0, 0.1]:
            c_s_sq = ((2.0 - alpha) / alpha) * ((lam - 1.0) / (3.0 * lam - 1.0))
            assert c_s_sq > 0.0
        for lam in [0.5, 0.8]:
            c_s_sq = ((2.0 - alpha) / alpha) * ((lam - 1.0) / (3.0 * lam - 1.0))
            assert c_s_sq < 0.0

    rg_results = hl_rg_flow.run_rg_arms()
    assert rg_results["validation_gate"]["passed"] is True

    rg_arms = rg_results["arms"]
    p31_summary = rg_arms["projectable_3p1_published"]["summary"]
    assert p31_summary["all_finite_fps_in_lam_lt_one_third"] is True
    assert p31_summary["any_finite_fp_reaches_lam_1"] is False
    assert p31_summary["gt1_low_lam_hits_lam1_singularity"] is True

    stability = rg_arms["ir_lambda_stability"]
    assert stability["all_d_beta_lam_d_lam_negative_above_1"] is True
    assert stability["all_d_beta_lam_d_lam_negative_below_1"] is True
    assert stability["lam_1_attracts_smoothly_in_ir"] is False

    pheno = rg_arms["khronon_phenomenology"]
    assert pheno["all_allowed_c_s_sq_positive"] is True
    assert pheno["n_allowed_with_cherenkov_and_msc"] > 0
    assert pheno["repo_theorem2_point"]["allowed_direct"] is False

    recovery = lorentz_recovery_arms.run_lorentz_recovery_arms()
    rec_arms = recovery["arms"]
    assert rec_arms["emergent_lorentz_matter"]["source_validation"]["passed"] is True
    assert rec_arms["emergent_lorentz_matter"]["natural_emergence"] is False
    assert rec_arms["susy_suppression"]["source_validation"]["passed"] is True
    assert rec_arms["susy_suppression"]["protects_matter_sector"] is True
    assert rec_arms["susy_suppression"]["protects_hl_khronon_gravity"] is False
    assert rec_arms["strong_coupling_scale"]["source_validation"]["passed"] is True
    assert (
        rec_arms["strong_coupling_scale"]["perturbative_ir_recovery_possible"] is False
    )

    cher_bounds = pheno["with_cherenkov_and_msc_gt_1mev"]
    print(
        format_claim_line(
            "unif11d.t2.khronon_cs_positivity",
            detail="c_s^2 > 0 iff lambda > 1 or lambda < 1/3",
        )
    )
    print(format_claim_line("unif11d.t2.khronon_cs_limit"))
    print(format_claim_line("unif11d.t2.khronon_cs_general_positivity"))
    print(format_claim_line("unif11d.t2.khronon_cherenkov_boundary"))
    print(format_claim_line("unif11d.t2.khronon_ppn_vanishing_locus"))
    print(
        format_claim_line(
            "unif11d.t2.hl_rg_published_arms",
            detail=(
                f"validation_gate=True, any_finite_fp_reaches_lam_1="
                f"{p31_summary['any_finite_fp_reaches_lam_1']}"
            ),
        )
    )
    print(
        format_claim_line(
            "unif11d.t2.lorentz_recovery_rescue_arms",
            detail=f"status={recovery['overall_ir_lorentz_recovery']['status']}",
        )
    )
    print(
        format_claim_line(
            "unif11d.t2.khronon_pheno_bounds",
            detail=(
                f"n_allowed={pheno['n_allowed_with_cherenkov_and_msc']}, "
                f"c_s^2 in [{cher_bounds['c_s_sq_min']:.2f}, {cher_bounds['c_s_sq_max']:.2e}]"
            ),
        )
    )
    print(format_claim_line("unif11d.t2.ir_lorentz_recovery_conjecture"))


def verify_theorem3_sphere_piercing() -> None:
    """Theorem 3: Curved-sphere piercing (2 intersections) and tunneling delay."""
    radius = 10.0
    u0 = C_LIGHT
    l_w = 2.69e-28

    for alpha in [0.0, 0.3, 0.7, 1.2]:
        b = radius * math.sin(alpha)
        x_entry = -math.sqrt(radius**2 - b**2)
        x_exit = +math.sqrt(radius**2 - b**2)
        chord = x_exit - x_entry
        assert math.isclose(chord, 2.0 * radius * math.cos(alpha), rel_tol=1e-12)
        dt_geom = chord / u0
        dt_tunnel = l_w / u0
        dt_pierce = dt_geom + dt_tunnel
        assert dt_pierce >= dt_geom > 0.0

    assert math.isclose(2.0 * radius * math.cos(math.pi / 2.0), 0.0, abs_tol=1e-12)
    print(
        format_claim_line(
            "unif11d.t3.sphere_piercing_chord",
            detail="chord = 2 R cos(alpha) across alpha in [0, 1.2]",
        )
    )
    print(
        format_claim_line(
            "unif11d.t3.piercing_tunneling_delay",
            detail=f"dt_tunnel={l_w / u0:.2e} s at Lw={l_w:.2e} m",
        )
    )


def verify_theorem4_null_0d_and_shapiro() -> None:
    """Theorem 4: Minkowski lightcone relation & curved-brane Shapiro delay."""
    dt = 2.5
    for beta in [0.0, 0.5, 1.0, 1.5]:
        dx = beta * C_LIGHT * dt
        ds_sq = (C_LIGHT * dt) ** 2 - dx**2
        if beta < 1.0:
            assert ds_sq > 0.0 and abs(dx) < C_LIGHT * abs(dt)
        elif beta == 1.0:
            assert math.isclose(ds_sq, 0.0, abs_tol=1e-12)
        else:
            assert ds_sq < 0.0 and abs(dx) > C_LIGHT * abs(dt)

    print(
        format_claim_line(
            "unif11d.t4.minkowski_lightcone",
            detail="null condition verified at beta=1.0",
        )
    )
    print(
        format_claim_line(
            "unif11d.t4.minkowski_timelike",
            detail="timelike condition verified for beta in {0, 0.5}",
        )
    )

    r_s_sun = (2.0 * G_NEWTON * M_SUN) / (C_LIGHT**2)
    c_coord_limb = (1.0 - r_s_sun / R_SUN) * C_LIGHT
    assert c_coord_limb < C_LIGHT

    dt_1pn = (r_s_sun / C_LIGHT) * math.log((4.0 * AU_M * AU_M) / (R_SUN**2))
    assert 1.0e-4 < dt_1pn < 1.5e-4

    dt_2pn_scale = (15.0 * math.pi / 8.0) * ((r_s_sun**2) / (C_LIGHT * R_SUN))
    assert 1.0e-11 < dt_2pn_scale < 1.0e-9

    r_0_lab = 0.1
    lw_bound = 2.69e-28
    rel_brane_dev = (lw_bound / r_0_lab) ** 2
    assert rel_brane_dev < 1.0e-53

    print(
        format_claim_line(
            "unif11d.t4.shapiro_solar_and_lab",
            detail=(
                f"dt_1PN={dt_1pn:.3e} s, dt_2PN={dt_2pn_scale:.3e} s, "
                f"(Lw/r0)^2={rel_brane_dev:.2e}"
            ),
        )
    )
    print(format_claim_line("unif11d.t4.shapiro_picosecond_benchmark"))
    print(format_claim_line("unif11d.t4.ligo_rotor_feasibility"))


def verify_theorem5_world_model_identifiability() -> None:
    """Theorem 5: Self-supervised discovery, 5-chart identifiability arms, and GP/SPD."""
    metrics = world_model_discovery.run_discovery_demo()
    assert abs(metrics["p_ang"] - 2.0) < 1e-6
    assert abs(metrics["w1"] + 1.0) < 1e-4

    id_results = identifiability_arms.run_identifiability_arms()
    agreement = id_results["summary"]["gauge_orbit_agreement"]
    assert agreement["zero_shift_lapse_maps_to_areal"]
    assert agreement["scale_invariant_dimensionless_lapse"]
    assert agreement["pullback_invariants_conserved_all_arms"]
    assert not agreement["absolute_scale_identifiable"]
    assert not agreement["zero_shift_ansatz_gp_invariant"]

    r_s = 1.0
    for r in [2.0, 5.0, 20.0]:
        f = 1.0 - r_s / r
        dt_gp_dr = math.sqrt(r_s / r) / f
        g_rr_gp = -(1.0 / f) + f * (dt_gp_dr**2)
        assert math.isclose(g_rr_gp, -1.0, rel_tol=1e-12)

    print(
        format_claim_line(
            "unif11d.t5.gp_spatial_flatness",
            detail="g_rr^{GP} = -1 for r in {2, 5, 20} r_s",
        )
    )
    print(format_claim_line("unif11d.t5.cholesky_spd_metric"))
    print(
        format_claim_line(
            "unif11d.t5.identifiability_chart_arms",
            detail=(
                f"5 charts x {len(id_results['seeds'])} seeds: "
                f"areal_r_err={id_results['arms']['areal_r']['f_max_abs_err_mean']:.2e}, "
                f"gp_shift_err={id_results['arms']['gullstrand_painleve']['f_max_abs_err_mean']:.2e}"
            ),
        )
    )


def main() -> None:
    """Execute all 11D unification claim checks and print the final summary banner."""
    verify_theorem1_orbifold_anomalies()
    verify_theorem2_hl_rg_flow()
    verify_theorem3_sphere_piercing()
    verify_theorem4_null_0d_and_shapiro()
    verify_theorem5_world_model_identifiability()
    print("ALL 11D UNIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
