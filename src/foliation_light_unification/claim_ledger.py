"""Machine-checked ledger of all theoretical, derived, assumed, and open claims.

Every claim asserted in ``verify_5d_sfed.py``, ``verify_11d_unification.py``,
and ``docs/theory/`` is registered here with one of five statuses:

- ``formal``: Lean 4 theorem or lemma in ``lean/FoliationVerification/*.lean``.
- ``derived``: Numerical or empirical computation backed by a Python verification
  function (``path/to/file.py::func``) or recorded experiment JSON
  (``experiments/*.json``).
- ``assumption``: Physical postulate, ansatz, or model hypothesis anchored to a
  literature citation key.
- ``observational``: Empirical astrophysical, cosmological, or laboratory bound
  anchored to a literature citation key.
- ``conjecture``: Open theoretical or scaling claim not yet proven or resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ClaimStatus = Literal[
    "formal",
    "derived",
    "assumption",
    "observational",
    "conjecture",
]

VALID_STATUSES: tuple[ClaimStatus, ...] = (
    "formal",
    "derived",
    "assumption",
    "observational",
    "conjecture",
)


@dataclass(frozen=True)
class Claim:
    """Single registered theoretical, empirical, or assumed claim."""

    identifier: str
    statement: str
    status: ClaimStatus
    evidence: str

    def format_line(self, detail: str = "") -> str:
        """Render an explicit status-tagged check line for CLI verification output."""
        tag = self.status.upper()
        if self.status == "formal":
            provenance = f"lean: {self.evidence}"
        elif self.status == "derived":
            provenance = f"source: {self.evidence}"
        elif self.status in ("assumption", "observational"):
            provenance = f"cite: {self.evidence}"
        else:
            provenance = self.evidence

        suffix = f" | {detail}" if detail else ""
        return f"[{tag}] {self.identifier}: {self.statement}{suffix} ({provenance})"


CLAIMS: tuple[Claim, ...] = (
    # ------------------------------------------------------------------
    # 5D Static Foliation Electrodynamics (5D-SFED)
    # ------------------------------------------------------------------
    Claim(
        identifier="sfed5d.dim.action_consistency",
        statement=(
            "5D Maxwell field and brane-interaction action terms carry SI action "
            "dimensions M L^2 T^-1."
        ),
        status="formal",
        evidence="FoliationVerification.Dimensions.s5Field_eq_action",
    ),
    Claim(
        identifier="sfed5d.dim.interaction_consistency",
        statement=(
            "5D brane-localized current interaction term carries SI action "
            "dimensions M L^2 T^-1."
        ),
        status="formal",
        evidence="FoliationVerification.Dimensions.s5Int_eq_action",
    ),
    Claim(
        identifier="sfed5d.t1.dispersion_product",
        statement=(
            "Fixed-w 5D null dispersion omega^2 = u0^2 (k^2 + kw^2) satisfies "
            "(omega / k) * (d omega / dk) = u0^2."
        ),
        status="formal",
        evidence="FoliationVerification.Kinematics.phase_group_velocity_product",
    ),
    Claim(
        identifier="sfed5d.t1.tilted_foliation_speed_identity",
        statement=(
            "For cos(psi) != 0, tilted foliation apparent speed satisfies "
            "u0 sec(psi) - uw tan(psi) = (u0 - uw sin(psi)) / cos(psi), exceeding u0 "
            "iff uw sin(psi) < u0 (1 - cos(psi)) for cos(psi) > 0."
        ),
        status="formal",
        evidence="FoliationVerification.Kinematics.tilted_foliation_speed_gt_iff",
    ),
    Claim(
        identifier="sfed5d.t1.tilted_foliation_speed",
        statement=(
            "Tilted foliation apparent speed u0 sec(psi) - uw tan(psi) matches "
            "omega / k3 numerically across inclination angles and bulk drift velocities."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_5d_sfed.py"
            "::verify_theorem1_foliation_speed"
        ),
    ),
    Claim(
        identifier="sfed5d.t1.foliation_speed_hypothesis",
        statement=(
            "Measured vacuum light speed c = u0 arises from relational clock-foliation "
            "pace along x^0 with photon zero-mode k_w = 0."
        ),
        status="assumption",
        evidence="giovannetti2015quantum",
    ),
    Claim(
        identifier="sfed5d.t2.slice_interference",
        statement=(
            "Extended 5D double-slit modes projected onto w = w_b yield destructive "
            "fringes and localized detector-integral contrast."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_5d_sfed.py"
            "::verify_theorem2_projection_interference"
        ),
    ),
    Claim(
        identifier="sfed5d.t2.no_photon_position_operator",
        statement=(
            "Massless 3+1D photons admit no local position density; discrete clicks "
            "require localized detector coupling and quantum postulates for g^(2)(0)=0."
        ),
        status="assumption",
        evidence="smith2007photon",
    ),
    Claim(
        identifier="sfed5d.t3.ew_kk_mass_bound",
        statement=(
            "Electroweak precision observables bound lowest warped bulk gauge KK mass "
            "to m_KK >= 23 TeV/c^2."
        ),
        status="observational",
        evidence="davoudiasl2000bulk",
    ),
    Claim(
        identifier="sfed5d.t3.kk_dispersion_delay",
        statement=(
            "R_eff(23 TeV) < 9e-21 m and 60-digit exact vs Taylor massive-mode arrival "
            "delays agree to < 1e-20 relative error."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_5d_sfed.py"
            "::verify_theorem3_dispersion_bounds"
        ),
    ),
    Claim(
        identifier="sfed5d.p4.cross_section_palindrome",
        statement=(
            "Sphere-through-plane cross-section area A(lam) = pi(R^2 - lam^2) "
            "reverses as a palindrome under foliation reversal lam -> -lam."
        ),
        status="formal",
        evidence="FoliationVerification.CrossSection.sphereArea_palindrome",
    ),
    Claim(
        identifier="sfed5d.p4.thermodynamic_arrow_boundary",
        statement=(
            "Thermodynamic arrow of time is governed by entropy boundary conditions "
            "rather than foliation parameter sign."
        ),
        status="assumption",
        evidence="giovannetti2015quantum",
    ),
    Claim(
        identifier="sfed5d.t5.lhaaso_grb_bound",
        statement=(
            "LHAASO GRB 221009A constrains LIV scales to E_QG,1 > 10 E_Pl and "
            "E_QG,2 > 6e-8 E_Pl."
        ),
        status="observational",
        evidence="cao2024stringent",
    ),
    Claim(
        identifier="sfed5d.t5.fermi_lat_grb_bound",
        statement=(
            "Fermi-LAT GRB 090510 constrains linear LIV scale to E_QG,1 > 7.6 E_Pl "
            "at ~31 GeV."
        ),
        status="observational",
        evidence="vasileiou2013constraints",
    ),
    Claim(
        identifier="sfed5d.t5.magic_grb_bound",
        statement=(
            "MAGIC GRB 190114C constrains E_QG,1 > 5.8e18 GeV and "
            "E_QG,2 > 6.3e10 GeV at ~1 TeV."
        ),
        status="observational",
        evidence="acciari2020bounds",
    ),
    Claim(
        identifier="sfed5d.t5.thick_brane_pw_bounds",
        statement=(
            "Thick-brane warp profile ln(cosh(w/Lw)), Page-Wootters decoherence "
            "Gamma_PW > 0, and LHAASO quadratic bound Lw < 2.69e-28 m hold."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_5d_sfed.py"
            "::verify_theorem5_thick_brane_and_pw"
        ),
    ),
    Claim(
        identifier="sfed5d.t6.rs_hierarchy_ansatz",
        statement=(
            "Randall-Sundrum warped geometry sigma(w) = k|w| with kL = 16 ln(10) "
            "scales IR mass parameters as M_IR = exp(-kL) M_Pl."
        ),
        status="assumption",
        evidence="randall1999large",
    ),
    Claim(
        identifier="sfed5d.t6.electroweak_hierarchy_eval",
        statement=(
            "Evaluating M_IR = exp(-kL) M_Pl at kL = 16 ln(10) yields ~1.22 TeV "
            "and L_IR ~ 1.62e-19 m."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_5d_sfed.py"
            "::verify_theorem6_hierarchy_and_toe"
        ),
    ),
    Claim(
        identifier="sfed5d.t7.k7_isometry_and_gp_ansatz",
        statement=(
            "11D manifold M_4 x K_7 (K_7 = CP^2 x S^2 x S^1) gives 12 SM gauge "
            "isometries and Gherghetta-Pomarol fermion mass hierarchies."
        ),
        status="assumption",
        evidence="duff1994kaluza",
    ),
    Claim(
        identifier="sfed5d.t7.gp_fermion_localization",
        statement=(
            "Bulk fermion zero-mode overlaps with an IR Higgs produce exponential "
            "Yukawa ratios m_f / M_IR = exp(-(c_L + c_R - 1) kL)."
        ),
        status="assumption",
        evidence="gherghetta2000bulk",
    ),
    Claim(
        identifier="sfed5d.t7.uv_scaling_and_gp_eval",
        statement=(
            "GP fermion mass ratios, HL power-counting [G_D]_UV = z - d_space = 0, "
            "and z=3 UV dispersion |dc/c| < 1e-59 satisfy LHAASO bounds."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_5d_sfed.py"
            "::verify_theorem7_unification_and_uv"
        ),
    ),
    Claim(
        identifier="sfed5d.t7.full_11d_toe_completion",
        statement=(
            "11D foliation-preserving unification dynamically generates the full SM "
            "chiral spectrum and UV-complete IR gravity without fine-tuning."
        ),
        status="conjecture",
        evidence="docs/theory/sfed-5d-theory-formulation.md#theorem-7",
    ),
    # ------------------------------------------------------------------
    # 11D Foliation-Preserving Unification
    # ------------------------------------------------------------------
    Claim(
        identifier="unif11d.t1.sm_anomaly_cancellation",
        statement=(
            "Per-generation SM hypercharges over Q cancel all 4 local gauge/grav "
            "anomaly sums."
        ),
        status="formal",
        evidence="FoliationVerification.Anomaly.anomaly_cancellation_n_generations",
    ),
    Claim(
        identifier="unif11d.t1.witten_su2_even",
        statement=("Per-generation SM SU(2)_L doublet count equals 4 (even)."),
        status="formal",
        evidence="FoliationVerification.Anomaly.su2Doublets_sm_even",
    ),
    Claim(
        identifier="unif11d.t1.orbifold_cs_inflow",
        statement=(
            "11D Chern-Simons inflow and twisted-sector boundary states cancel "
            "fixed-plane tadpoles on M_4 x K_7/Z_2."
        ),
        status="assumption",
        evidence="witten1996five",
    ),
    Claim(
        identifier="unif11d.t2.khronon_cs_positivity",
        statement=(
            "For 0 < alpha < 2, khronon c_s^2 = ((2-alpha)/alpha)*((lambda-1)/(3*lambda-1)) "
            "> 0 iff (lambda > 1 or lambda < 1/3)."
        ),
        status="formal",
        evidence="FoliationVerification.Khronon.cs_sq_pos_iff",
    ),
    Claim(
        identifier="unif11d.t2.khronon_cs_limit",
        statement=(
            "Along alpha = kappa*(lambda-1) with kappa > 0, khronon c_s^2 "
            "approaches 1/kappa as lambda -> 1+."
        ),
        status="formal",
        evidence="FoliationVerification.Khronon.cs_sq_tendsto_inv_kappa",
    ),
    Claim(
        identifier="unif11d.t2.khronon_cs_general_positivity",
        statement=(
            "For 0 < alpha < 2 and beta < 1, general non-projectable khronon "
            "c_s^2(alpha, beta, lambda) > 0 iff (lambda > 1 or lambda < 1/3)."
        ),
        status="formal",
        evidence="FoliationVerification.Khronon.cs_sq_general_pos_iff",
    ),
    Claim(
        identifier="unif11d.t2.khronon_cherenkov_boundary",
        statement=(
            "At beta = 0 with 0 < alpha < 2 and lambda > 1, Cherenkov-free "
            "khronon propagation c_s^2 >= 1 holds iff alpha <= (lambda - 1) / (2*lambda - 1)."
        ),
        status="formal",
        evidence="FoliationVerification.Khronon.cs_sq_ge_one_iff_beta_zero",
    ),
    Claim(
        identifier="unif11d.t2.khronon_ppn_vanishing_locus",
        statement=(
            "Along the locus alpha = 2*beta, both preferred-frame PPN parameters "
            "alpha_1 and alpha_2 vanish identically."
        ),
        status="formal",
        evidence="FoliationVerification.Khronon.ppn_vanish_of_alpha_eq_two_beta",
    ),
    Claim(
        identifier="unif11d.t2.hl_rg_published_arms",
        statement=(
            "1-loop projectable 3+1D HL RG reproduces all 4 Table 1 and 8 Table 2 "
            "fixed points (arXiv:2110.14688) and (2+1)D FP (15/14, 0); no finite FP "
            "reaches lambda=1 and beta_lambda has a 1/(lambda-1) pole with d(beta_lambda)/d(lambda) < 0."
        ),
        status="derived",
        evidence="experiments/hl_rg_arms_results.json",
    ),
    Claim(
        identifier="unif11d.t2.lorentz_recovery_rescue_arms",
        statement=(
            "Standalone matter RG requires >= 10^34 e-folds; SUSY protects matter "
            "(m_SUSY/M_* <= 10^-11) but destabilizes khronon; M_* <= sqrt(alpha) M_P "
            "precludes perturbative lambda -> 1, alpha -> 0 recovery."
        ),
        status="derived",
        evidence="experiments/lorentz_recovery_arms_results.json",
    ),
    Claim(
        identifier="unif11d.t2.khronon_pheno_bounds",
        statement=(
            "GW170817, solar-system PPN (alpha_1, alpha_2), BBN, and Cherenkov/M_SC "
            "bounds yield 16,584 viable khronon points with c_s^2 in [1.0, 7.46e14] "
            "(experiments/hl_rg_arms_results.json)."
        ),
        status="observational",
        evidence="blas2010consistent",
    ),
    Claim(
        identifier="unif11d.t2.ir_lorentz_recovery_conjecture",
        statement=(
            "IR Lorentz recovery (lambda, beta, alpha) -> (1, 1, 0) and c_eff -> u0 "
            "is refuted in 1-loop projectable HL and remains open only conditionally "
            "via SUSY matter protection plus non-projectable khronon away from exact GR."
        ),
        status="conjecture",
        evidence=(
            "open: refuted in 1-loop projectable HL; conditionally open under SUSY "
            "matter + non-projectable khronon (lorentz_recovery_arms_results.json)"
        ),
    ),
    Claim(
        identifier="unif11d.t3.sphere_piercing_chord",
        statement=(
            "Line at impact parameter b = R sin(alpha) meets circle of radius R > 0 at "
            "two points for alpha in [0, pi/2) with chord distance 2 R cos(alpha)."
        ),
        status="formal",
        evidence="FoliationVerification.Kinematics.chord_intersection",
    ),
    Claim(
        identifier="unif11d.t3.piercing_tunneling_delay",
        statement=(
            "Curved-sphere piercing delay equals geometric chord time 2R cos(alpha)/u0 "
            "plus thick-brane tunneling scale L_w / u0."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_11d_unification.py"
            "::verify_theorem3_sphere_piercing"
        ),
    ),
    Claim(
        identifier="unif11d.t4.minkowski_lightcone",
        statement=("For c > 0, c^2 dt^2 - dx^2 = 0 iff |dx| = c|dt|."),
        status="formal",
        evidence="FoliationVerification.Kinematics.minkowski_null_iff",
    ),
    Claim(
        identifier="unif11d.t4.minkowski_timelike",
        statement=("For c > 0, c^2 dt^2 - dx^2 > 0 iff |dx| < c|dt|."),
        status="formal",
        evidence="FoliationVerification.Kinematics.minkowski_timelike_iff",
    ),
    Claim(
        identifier="unif11d.t4.shapiro_solar_and_lab",
        statement=(
            "Schwarzschild lapse modulation reproduces solar 1PN (~118 us) and 2PN "
            "(~246 ps) Shapiro delays and satisfies (L_w/r_0)^2 < 1e-53."
        ),
        status="derived",
        evidence=(
            "src/foliation_light_unification/verify_11d_unification.py"
            "::verify_theorem4_null_0d_and_shapiro"
        ),
    ),
    Claim(
        identifier="unif11d.t4.shapiro_picosecond_benchmark",
        statement=(
            "Solar grazing exact/2PN Shapiro corrections provide a picosecond-level "
            "GR benchmark for curved-brane light propagation."
        ),
        status="observational",
        evidence="barco2025picosecond",
    ),
    Claim(
        identifier="unif11d.t4.ligo_rotor_feasibility",
        statement=(
            "Advanced LIGO-class meter-scale rotor interferometry constrains anomalous "
            "laboratory Shapiro deviations."
        ),
        status="observational",
        evidence="ballmer2010feasibility",
    ),
    Claim(
        identifier="unif11d.t5.gp_spatial_flatness",
        statement=(
            "For r > r_s > 0, Gullstrand-Painleve slicing yields flat spatial radial "
            "metric component g_rr^{GP} = -1."
        ),
        status="formal",
        evidence="FoliationVerification.Metric.gullstrand_painleve_g_rr_eq_neg_one",
    ),
    Claim(
        identifier="unif11d.t5.cholesky_spd_metric",
        statement=(
            "Lower-triangular matrix L with positive diagonal yields positive-definite "
            "Cholesky metric L * L^T."
        ),
        status="formal",
        evidence="FoliationVerification.WorldModel.cholesky_metric_posDef",
    ),
    Claim(
        identifier="unif11d.t5.identifiability_chart_arms",
        statement=(
            "5-chart, 5-seed self-supervised discovery characterizes empirical "
            "identifiability vs gauge/scale degeneracies across coordinate charts."
        ),
        status="derived",
        evidence="experiments/identifiability_arms_results.json",
    ),
    Claim(
        identifier="unif11d.t5.sota_5seed_experiment_arms",
        statement=(
            "5-seed coordinate-free GeneralSelfSupervisedWorldModel ablation arms "
            "across 5 systems (Schwarzschild, Kerr, ThickBrane5D, DoublePendulum, "
            "Orbital5D_3DOF)."
        ),
        status="derived",
        evidence="experiments/experiment_arms_5seed_results.json",
    ),
    Claim(
        identifier="unif11d.t5.fput10d_jvp_benchmark",
        statement=(
            "O(1)-in-DOF JVP Coriolis vectorization and 10-DOF FPUT10D 3-seed "
            "benchmark across 6 model configurations."
        ),
        status="derived",
        evidence="experiments/benchmark_10dof_results.json",
    ),
    Claim(
        identifier="unif11d.t5.klein_gordon_10dof_benchmark",
        statement=(
            "10-DOF (20D phase-space) 1+1D relativistic nonlinear Klein-Gordon "
            "(phi^4) lattice field 3-seed benchmark across 6 model configurations."
        ),
        status="derived",
        evidence="experiments/benchmark_klein_gordon_10dof_results.json",
    ),
)

CLAIM_INDEX: dict[str, Claim] = {claim.identifier: claim for claim in CLAIMS}
if len(CLAIM_INDEX) != len(CLAIMS):
    raise ValueError("Duplicate claim identifiers detected in CLAIMS")


def get_claim(identifier: str) -> Claim:
    """Return a registered Claim by its unique identifier."""
    return CLAIM_INDEX[identifier]


def format_claim_line(identifier: str, detail: str = "") -> str:
    """Format a registered claim with an explicit status tag for stdout."""
    return get_claim(identifier).format_line(detail=detail)


def claims_by_status(status: ClaimStatus) -> tuple[Claim, ...]:
    """Return all registered claims matching ``status``."""
    return tuple(claim for claim in CLAIMS if claim.status == status)
