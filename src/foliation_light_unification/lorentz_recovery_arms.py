"""Lorentz-recovery rescue arms for 11D foliation / Hořava–Lifshitz gravity.

Evaluates three candidate mechanisms for low-energy Lorentz invariance recovery
against exact published formulas and observational bounds:

1. ``emergent_lorentz_matter`` — Logarithmic 1-loop RG running of limiting-speed
   differences delta c = c_1 - c_2 in Lifshitz / matter-Yukawa theories:
   Iengo, Russo, Serone (2009), JHEP 11 (2009) 020, arXiv:0906.3477,
   Eqs. (1.1)-(1.4), (3.41), (5.24)-(5.28), (6.3); cf. Chadha & Nielsen,
   Nucl. Phys. B 217 (1983) 125 (pre-arXiv).
2. ``susy_suppression`` — Supersymmetric protection forbidding dim-3/4 LV
   operators in MSSM matter and the soft-breaking suppression (m_SUSY / M_*)^2,
   plus the khronon supersymmetrization obstruction:
   Groot Nibbelink & Pospelov (2005), Phys. Rev. Lett. 94, 081601,
   arXiv:hep-ph/0404271, Sec. III (labels drsusy, photon, pheno) and Sec. V
   (label whatitturnsouttobe); Pujolàs & Sibiryakov (2012), JHEP 01 (2012) 062,
   arXiv:1109.4495, Eqs. (19), (21), (55), (60).
3. ``strong_coupling_scale`` — Low-energy strong-coupling scale Lambda_SC of the
   HL scalar mode and perturbative obstruction to lambda -> 1, alpha -> 0:
   Blas, Pujolàs, Sibiryakov (2010), Phys. Lett. B 688, 350, arXiv:0912.0550,
   Eqs. (17), (21), (22), (35)-(38); arXiv:0909.3525, Eqs. (16)-(19);
   arXiv:1007.3503, Sec. 3.2; arXiv:1711.08845, Eq. (13).
"""

from __future__ import annotations

import math
from typing import Any

# Physical constants (GeV / eV / SI conversions)
M_PLANCK_GEV = 1.2209e19  # Unreduced Planck mass M_Pl (verify_5d_sfed.py)
M_PLANCK_REDUCED_GEV = 2.435e18  # Reduced Planck mass M_P = M_Pl / sqrt(8 pi)
H0_GEV = 1.44e-42  # Present Hubble scale ~ 67.4 km/s/Mpc in GeV
HBAR_C_EV_M = 1.973269804e-7  # hbar * c in eV * m
M_ELECTRON_GEV = 5.1099895e-4  # Electron mass in GeV
M_EW_GEV = 100.0  # Electroweak scale in GeV


def liv_observational_bounds() -> dict[str, float]:
    """Observational LIV bounds from verify_5d_sfed.py and arXiv:0906.3477.

    Returns fractional speed-difference bounds |delta c / c| (dimensionless):
    - lhaaso_grb221009a_n1: 10 TeV / (10 * M_Pl) from verify_5d_sfed.py (cao2024stringent)
    - lhaaso_grb221009a_n2: 1.5 * (10 TeV / (6e-8 * M_Pl))^2 from verify_5d_sfed.py
    - fermi_lat_grb090510_n1: 31 GeV / (7.6 * M_Pl) from verify_5d_sfed.py (vasileiou2013constraints)
    - magic_grb190114c_n1: 1 TeV / 5.8e18 GeV from verify_5d_sfed.py (acciari2020bounds)
    - fermi_grb080916c_dc2: |c^2(1 MeV) - c^2(10 GeV)| <= 1e-17, arXiv:0906.3477 Eq. (6.3)
    - coleman_glashow_matter: |delta c| ~ 1e-22 from |delta c^2| ~ 1e-(21..23), arXiv:0906.3477 Sec. 1 & 6
    """
    e_pl_ev = M_PLANCK_GEV * 1.0e9
    return {
        "lhaaso_grb221009a_n1": 1.0e13 / (10.0 * e_pl_ev),
        "lhaaso_grb221009a_n2": 1.5 * (1.0e13 / (6.0e-8 * e_pl_ev)) ** 2,
        "fermi_lat_grb090510_n1": 31.0e9 / (7.6 * e_pl_ev),
        "magic_grb190114c_n1": 1.0e12 / 5.8e27,
        "fermi_grb080916c_dc2": 1.0e-17,
        "coleman_glashow_matter": 1.0e-22,
    }


def ir_yukawa_delta_c_ratio(alpha_0: float, n_efolds: float) -> float:
    """IR suppression ratio delta c(mu) / delta c(M_*) in 1-loop Yukawa model.

    Citation: Iengo, Russo, Serone (2009), arXiv:0906.3477, Sec. 5.3, Eq. (5.28)
    (label ``RGIRYukawa``):
        alpha(t) = alpha_0 / (1 - (5 / (2*pi)) * alpha_0 * t)
        delta c(t) = delta c_0 * (alpha(t) / alpha_0)^(7/15)
    where t = ln(mu / M_*) = -N_efolds <= 0 in the IR.
    """
    if alpha_0 <= 0.0 or n_efolds < 0.0:
        raise ValueError("alpha_0 must be positive and n_efolds non-negative.")
    alpha_ratio = 1.0 / (1.0 + (5.0 / (2.0 * math.pi)) * alpha_0 * n_efolds)
    return alpha_ratio ** (7.0 / 15.0)


def ir_yukawa_required_efolds(alpha_0: float, dc_uv: float, dc_bound: float) -> float:
    """E-folds N = ln(M_* / mu_IR) needed to suppress dc_uv to dc_bound.

    Inverted analytically from arXiv:0906.3477, Eq. (5.28) (label ``RGIRYukawa``).
    """
    if dc_uv <= dc_bound:
        return 0.0
    factor = (dc_uv / dc_bound) ** (15.0 / 7.0) - 1.0
    return (2.0 * math.pi / (5.0 * alpha_0)) * factor


def uv_two_scalar_delta_c2(
    delta_c2_0: float,
    delta_g_0: float,
    delta_h_0: float,
    c0_sq: float,
    l4_times_t: float,
) -> float:
    """UV 1-loop RG evolution of delta c^2 in the z=2, D=4 two-scalar Lifshitz model.

    Citation: Iengo, Russo, Serone (2009), arXiv:0906.3477, Sec. 3.2, Eq. (3.41)
    (label ``deltaRG``), taking g(t)/g_0 = 1 / (1 - (3/8) * l_4 * t) from solution 1)
    of Eq. (3.27)-(3.30) and Eq. (3.24) (label ``clases``) with x = 3/8.
    """
    g_ratio = 1.0 / (1.0 - (3.0 / 8.0) * l4_times_t)
    return (
        delta_c2_0 * (g_ratio ** (1.0 / 3.0))
        + (c0_sq * l4_times_t / 8.0) * (g_ratio ** (4.0 / 3.0)) * delta_g_0
        + c0_sq * ((g_ratio ** (1.0 / 3.0)) - 1.0) * delta_h_0
    )


def validate_emergent_lorentz_sources() -> dict[str, Any]:
    """Reproduce published numerical benchmarks from arXiv:0906.3477."""
    # 1. Fermi GRB 080916C bound on logarithmic speed coefficient |f| (Eq. 1.4 & 6.3)
    # |c^2(1 MeV) - c^2(10 GeV)| = |f * ln(10 GeV / 1 MeV)| <= 1e-17
    dc2_fermi = 1.0e-17
    t_fermi = math.log(10.0e9 / 1.0e6)  # ln(10^4) = 9.21034
    f_bound = dc2_fermi / t_fermi
    # Paper quotes rough bound |f| <= 10^-16 (conservative order of magnitude)
    fermi_reproduced = (1.0e-18 < f_bound < 1.0e-16) and math.isclose(
        t_fermi, 4.0 * math.log(10.0), rel_tol=1e-12
    )

    # 2. UV 2-scalar Fig. 1(a)-(b) over 40 orders of magnitude (l4 * t = -40 * ln(10))
    # Demonstrates slow logarithmic running even over 40 decades!
    l4_t_40 = -40.0 * math.log(10.0)
    fig1a_ir = uv_two_scalar_delta_c2(1.0e-8, 0.0, 0.0, 1.0, l4_t_40)
    fig1b_ir = uv_two_scalar_delta_c2(0.0, -1.0e-2, -1.0e-2, 1.0, l4_t_40)
    uv_40dec_slow = (1.0e-9 < fig1a_ir < 1.0e-8) and (1.0e-3 < fig1b_ir < 1.0e-2)

    if not (fermi_reproduced and uv_40dec_slow):
        raise RuntimeError(
            "Validation failed against arXiv:0906.3477 numerical checks."
        )

    return {
        "passed": True,
        "fermi_grb080916c_f_bound": f_bound,
        "fermi_grb080916c_ln_ratio": t_fermi,
        "uv_fig1a_40dec_dc2": fig1a_ir,
        "uv_fig1b_40dec_dc2": fig1b_ir,
    }


def arm_emergent_lorentz_matter() -> dict[str, Any]:
    """Arm 1: Can 1-loop matter RG running suppress O(1) UV delta c to IR bounds?"""
    validation = validate_emergent_lorentz_sources()
    bounds = liv_observational_bounds()

    n_pl_ew = math.log(M_PLANCK_GEV / M_EW_GEV)
    n_pl_me = math.log(M_PLANCK_GEV / M_ELECTRON_GEV)
    n_pl_h0 = math.log(M_PLANCK_GEV / H0_GEV)

    couplings = {"alpha_qed": 1.0 / 137.036, "alpha_0.1": 0.1, "alpha_0.3": 0.3}
    suppression_over_physical_hierarchies: dict[str, dict[str, float]] = {}
    required_efolds_from_o1: dict[str, dict[str, float]] = {}

    for c_name, alpha0 in couplings.items():
        suppression_over_physical_hierarchies[c_name] = {
            "ratio_pl_to_ew_39efolds": ir_yukawa_delta_c_ratio(alpha0, n_pl_ew),
            "ratio_pl_to_me_52efolds": ir_yukawa_delta_c_ratio(alpha0, n_pl_me),
            "ratio_pl_to_h0_140efolds": ir_yukawa_delta_c_ratio(alpha0, n_pl_h0),
        }
        required_efolds_from_o1[c_name] = {
            b_name: ir_yukawa_required_efolds(alpha0, 1.0, b_val)
            for b_name, b_val in bounds.items()
        }

    return {
        "source_validation": validation,
        "note_chadha_nielsen": (
            "Chadha & Nielsen (Nucl. Phys. B 217 (1983) 125) is pre-arXiv and shows the "
            "same generic logarithmic IR attraction; exact 1-loop coefficients here are "
            "taken verbatim from Iengo, Russo, Serone (arXiv:0906.3477, Eq. (5.28))."
        ),
        "physical_efolds": {
            "planck_to_ew": n_pl_ew,
            "planck_to_electron": n_pl_me,
            "planck_to_hubble": n_pl_h0,
        },
        "bounds_used": bounds,
        "suppression_over_physical_hierarchies": suppression_over_physical_hierarchies,
        "required_efolds_from_delta_c_1": required_efolds_from_o1,
        "natural_emergence": False,
        "verdict": (
            "Refuted as a standalone mechanism: logarithmic IR running (alpha(mu)/alpha_0)^(7/15) "
            "suppresses O(1) UV delta c by only ~0.27-0.84 over Planck-to-electron (51.5 e-folds), "
            "requiring >= 10^34 e-folds (or UV fine-tuning delta c(M_*) <= 10^-16 to 10^-22) to "
            "satisfy LHAASO/Fermi-LAT/matter bounds."
        ),
    }


def susy_induced_delta_c(m_susy_gev: float, m_lv_gev: float) -> float:
    """Leading SUSY-broken dim-4 Lorentz-violating speed shift (m_SUSY / M_LV)^2.

    Citation: Pujolàs & Sibiryakov (2012), arXiv:1109.4495, Sec. 3, Eq. (21)
    (label ``LVdim6``) and discussion below Eq. (21): soft SUSY breaking at
    m_SUSY transmits dim-6 SUSY LV operators to dim-4 with suppression
    m_SUSY^2 / M_LV^2; cf. Groot Nibbelink & Pospelov (2005),
    arXiv:hep-ph/0404271, Sec. V (label ``whatitturnsouttobe``).
    """
    return (m_susy_gev / m_lv_gev) ** 2


def validate_susy_sources() -> dict[str, Any]:
    """Reproduce published numerical benchmarks from hep-ph/0404271 & 1109.4495."""
    # arXiv:hep-ph/0404271 Sec. III (label drsusy): dim-5 SUSY LV modifies fermion
    # dispersion by Delta(E^2) ~ m^2 * E / M; compare at m=m_e, E=10 TeV, M=M_Pl
    # against non-SUSY dim-5 E^3 / M.
    e_tev = 1.0e4  # GeV
    susy_dim5_frac = (M_ELECTRON_GEV**2 * e_tev / M_PLANCK_GEV) / (e_tev**2)
    nonsusy_dim5_frac = e_tev / M_PLANCK_GEV
    # Nuclear clock-comparison bound in hep-ph/0404271 Sec. III (label pheno):
    # H_eff ~ (10^-5 - 10^-3) M^-1 (1 GeV)^2 (N.I), constraining |N|/M < 10^-5 M_Pl^-1
    clock_bound_gev_inv = 1.0e-5 / M_PLANCK_GEV
    if not (susy_dim5_frac < 1.0e-25 and nonsusy_dim5_frac > 1.0e-16):
        raise RuntimeError("Validation failed against arXiv:hep-ph/0404271 scaling.")
    return {
        "passed": True,
        "susy_dim5_disp_frac_at_10tev": susy_dim5_frac,
        "nonsusy_dim5_disp_frac_at_10tev": nonsusy_dim5_frac,
        "clock_comparison_n_over_m_bound_gev_inv": clock_bound_gev_inv,
    }


def arm_susy_suppression() -> dict[str, Any]:
    """Arm 2: SUSY suppression of matter/gauge LIV and khronon obstruction."""
    validation = validate_susy_sources()
    bounds = liv_observational_bounds()

    max_ratio_by_bound = {b_name: math.sqrt(b_val) for b_name, b_val in bounds.items()}
    # Evaluate delta_c for m_SUSY = 1 TeV and 100 TeV across representative M_*
    sample_scenarios: list[dict[str, float | bool]] = []
    for m_susy in (1.0e3, 1.0e5):
        for m_star in (1.0e11, 1.0e15, M_PLANCK_GEV):
            dc = susy_induced_delta_c(m_susy, m_star)
            sample_scenarios.append(
                {
                    "m_susy_gev": m_susy,
                    "m_star_gev": m_star,
                    "m_susy_over_m_star": m_susy / m_star,
                    "predicted_delta_c": dc,
                    "passes_lhaaso_n1": dc < bounds["lhaaso_grb221009a_n1"],
                    "passes_fermi_lat": dc < bounds["fermi_lat_grb090510_n1"],
                    "passes_coleman_glashow": dc < bounds["coleman_glashow_matter"],
                }
            )

    return {
        "source_validation": validation,
        "max_m_susy_over_m_star_by_bound": max_ratio_by_bound,
        "sample_scenarios": sample_scenarios,
        "protects_matter_sector": True,
        "protects_hl_khronon_gravity": False,
        "khronon_obstruction_citation": (
            "arXiv:1109.4495, Sec. 6, Eqs. (55) and (60) (labels khronoU, vis): "
            "supersymmetrizing the khronon forces complexification of phi, destroying the "
            "real unitary time-gauge and reintroducing fourth-order time derivatives (ghost/fast "
            "instabilities); additionally Redigolo (2011) proves anisotropic Lifshitz gauge "
            "theories cannot realize the 3D non-relativistic SUSY algebra."
        ),
        "verdict": (
            "Viable for matter/gauge sectors when m_SUSY/M_* <= 10^-11 (TeV SUSY with M_* >= 10^14 GeV "
            "gives delta c <= 10^-22), solving matter fine-tuning; however, arXiv:1109.4495 proves "
            "khronon / Horava gravity itself cannot be directly supersymmetrized without instability."
        ),
    }


def nonprojectable_strong_coupling_scale_gev(
    alpha: float, m_p_gev: float = M_PLANCK_REDUCED_GEV
) -> float:
    """Naive low-energy strong coupling scale Lambda = sqrt(alpha) * M_P.

    Citation: Blas, Pujolàs, Sibiryakov (2010), arXiv:0912.0550, Eq. (21)
    (label ``Lambda``), assuming |lambda - 1| ~ alpha << 1.
    """
    return math.sqrt(alpha) * m_p_gev


def validate_strong_coupling_sources() -> dict[str, Any]:
    """Reproduce exact numerical benchmarks in arXiv:0912.0550."""
    # 1. Non-projectable upper bound M_* < sqrt(alpha)*M_P at alpha = 4e-7 -> ~ 1.5e15 GeV
    # Citation: arXiv:0912.0550, Eqs. (22) (label M*Lambda), (35)-(36) (labels estim, Lambdapheno)
    alpha_ppn = 4.0e-7
    lambda_nonproj = nonprojectable_strong_coupling_scale_gev(alpha_ppn)

    # 2. Projectable upper bound M_* <= (H0^2 * M_P)^(1/3) ~ (1000 km)^-1
    # Citation: arXiv:0912.0550, Sec. 3 (lines 785-800)
    m_star_proj_max_gev = (H0_GEV * H0_GEV * M_PLANCK_REDUCED_GEV) ** (1.0 / 3.0)
    m_star_proj_max_ev = m_star_proj_max_gev * 1.0e9
    inv_1000km_ev = HBAR_C_EV_M / 1.0e6  # 1000 km = 1e6 m
    m_star_newton_min_ev = 0.1  # arXiv:0912.0550 Eq. (37) (label lowermild)

    if not (1.0e15 <= lambda_nonproj <= 2.0e15):
        raise RuntimeError(
            "Validation failed for non-projectable Lambda_pheno in arXiv:0912.0550."
        )
    if not (0.5 < (m_star_proj_max_ev / inv_1000km_ev) < 2.0):
        raise RuntimeError(
            "Validation failed for projectable M_* bound in arXiv:0912.0550."
        )

    return {
        "passed": True,
        "nonproj_lambda_at_alpha_4e7_gev": lambda_nonproj,
        "proj_m_star_max_ev": m_star_proj_max_ev,
        "inv_1000km_ev": inv_1000km_ev,
        "newton_lower_bound_ev": m_star_newton_min_ev,
        "proj_ruled_out_orders_of_magnitude": math.log10(
            m_star_newton_min_ev / m_star_proj_max_ev
        ),
    }


def arm_strong_coupling_scale() -> dict[str, Any]:
    """Arm 3: Strong-coupling obstruction to perturbative lambda -> 1, alpha -> 0."""
    validation = validate_strong_coupling_sources()

    # Minimum allowed alpha and |lambda - 1| for perturbative UV completion M_* <= sqrt(alpha) M_P
    # across benchmark lower bounds on M_*: 1 meV (BBH), 0.1 eV (Newton 10 um), 10^10 GeV (GRB).
    m_star_floors_gev = {
        "bbh_1mev": 1.0e-12,
        "newton_10um_0.1ev": 1.0e-10,
        "grb_universal_1e10gev": 1.0e10,
    }
    implied_alpha_floors: dict[str, dict[str, float]] = {}
    for label, m_min in m_star_floors_gev.items():
        alpha_min = (m_min / M_PLANCK_REDUCED_GEV) ** 2
        implied_alpha_floors[label] = {
            "m_star_min_gev": m_min,
            "alpha_and_lam_minus_1_min": alpha_min,
            "lambda_sc_at_alpha_4e7_gev": nonprojectable_strong_coupling_scale_gev(
                4.0e-7
            ),
        }

    # Check what happens to Lambda_SC as lambda -> 1 (alpha ~ lambda - 1 -> 0)
    lam_scan = [1.0e-2, 1.0e-4, 4.0e-7, 1.0e-10, 1.0e-16, 1.0e-30]
    scan_records = [
        {
            "alpha_or_lam_minus_1": eps,
            "lambda_sc_nonproj_gev": nonprojectable_strong_coupling_scale_gev(eps),
            "lambda_sc_proj_gev": eps * M_PLANCK_REDUCED_GEV,
            "passes_grb_1e10gev": nonprojectable_strong_coupling_scale_gev(eps)
            >= 1.0e10,
            "passes_newton_0.1ev": nonprojectable_strong_coupling_scale_gev(eps)
            >= 1.0e-10,
        }
        for eps in lam_scan
    ]

    return {
        "source_validation": validation,
        "implied_alpha_and_lam_floors": implied_alpha_floors,
        "lambda_to_1_scan": scan_records,
        "perturbative_ir_recovery_possible": False,
        "verdict": (
            "Perturbative recovery lambda -> 1, alpha -> 0 is impossible: weak coupling requires "
            "M_* <= sqrt(alpha) M_P (arXiv:0912.0550 Eq. 22), forcing alpha, |lambda - 1| >= "
            "(M_*/M_P)^2 > 0 (~1.7e-17 if M_* >= 10^10 GeV, ~1.7e-57 if M_* >= 0.1 eV) and "
            "leaving a gapless scalar mode down to the lowest energies. Projectable HL in the "
            "weakly coupled regime gives M_* <= 2e-13 eV, ruled out by >11 orders of magnitude."
        ),
    }


def run_lorentz_recovery_arms() -> dict[str, Any]:
    """Run all three Lorentz-recovery rescue arms and return structured summary."""
    arm1 = arm_emergent_lorentz_matter()
    arm2 = arm_susy_suppression()
    arm3 = arm_strong_coupling_scale()

    return {
        "arms": {
            "emergent_lorentz_matter": arm1,
            "susy_suppression": arm2,
            "strong_coupling_scale": arm3,
        },
        "overall_ir_lorentz_recovery": {
            "status": "open_conditionally_via_susy_matter_plus_tuned_nonproj_khronon",
            "pure_projectable_3p1_hl": "refuted (no lambda=1 IR fixed point; lambda=1 is a 1/(lambda-1) pole; weak-coupling M_* <= 2e-13 eV ruled out)",
            "matter_sector_emergent_rg": "refuted as standalone (logarithmic running needs >10^34 e-folds from O(1) UV delta c)",
            "matter_sector_with_susy": "viable (m_SUSY / M_* <= 10^-11 forbids dim-3/4 LV in MSSM, solving matter fine-tuning)",
            "gravity_sector_nonprojectable_khronon": (
                "phenomenologically viable ONLY away from exact GR limit: M_* <= sqrt(alpha)*M_P <= 1.5e15 GeV "
                "and alpha, |lambda-1| >= (M_*/M_P)^2 > 0, leaving an exact gapless scalar mode and no "
                "perturbative lambda -> 1 recovery; SUSY cannot directly protect the khronon (arXiv:1109.4495 Sec. 6)."
            ),
        },
    }
