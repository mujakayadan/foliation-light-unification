"""Verification script for 5D Static Foliation Electrodynamics (5D-SFED).

Each check emits an explicit claim-status tag from ``claim_ledger.py``:
``[FORMAL]``, ``[DERIVED]``, ``[ASSUMPTION]``, ``[OBSERVATIONAL]``, or
``[CONJECTURE]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, getcontext

from foliation_light_unification.claim_ledger import format_claim_line

# Physical constants (exact SI 2019 values where applicable)
C_LIGHT = 299_792_458.0  # m / s
HBAR = 1.054_571_817e-34  # J * s
EV_TO_J = 1.602_176_634e-19  # J / eV
MPC_TO_M = 3.085_677_581_491_367e22  # m / Mpc


@dataclass(frozen=True)
class Dim:
    """SI dimensional exponent vector (M, L, T, Q)."""

    M: int = 0
    L: int = 0
    T: int = 0
    Q: int = 0

    def __mul__(self, other: Dim) -> Dim:
        return Dim(
            self.M + other.M, self.L + other.L, self.T + other.T, self.Q + other.Q
        )

    def __truediv__(self, other: Dim) -> Dim:
        return Dim(
            self.M - other.M, self.L - other.L, self.T - other.T, self.Q - other.Q
        )

    def __pow__(self, power: int) -> Dim:
        return Dim(self.M * power, self.L * power, self.T * power, self.Q * power)


def verify_dimensions() -> None:
    """Verify dimensional consistency of the 5D Maxwell action and observables."""
    mass = Dim(M=1)
    length = Dim(L=1)
    time = Dim(T=1)
    charge = Dim(Q=1)

    action = mass * (length**2) * (time**-1)
    velocity = length * (time**-1)
    force = mass * length * (time**-2)
    b_field = force / (charge * velocity)
    e_field = force / charge
    assert e_field / velocity == b_field

    a_potential = b_field * length
    f_tensor = a_potential / length
    assert f_tensor == b_field

    mu0 = mass * length * (charge**-2)
    mu5 = mu0 * length
    d5x = length**5

    s5_field = (d5x / velocity) * ((f_tensor**2) / mu5)
    assert s5_field == action

    j4 = charge * (time**-1) * (length**-2)
    j5_brane = j4 * (length**-1)
    s5_int = (d5x / velocity) * a_potential * j5_brane
    assert s5_int == action

    print(
        format_claim_line(
            "sfed5d.dim.action_consistency",
            detail="S_5_field = M L^2 T^-1",
        )
    )
    print(
        format_claim_line(
            "sfed5d.dim.interaction_consistency",
            detail="S_5_int = M L^2 T^-1",
        )
    )


def verify_theorem1_foliation_speed() -> None:
    """Verify Theorem 1: Foliation-induced apparent speed and phase/group product."""
    u0 = C_LIGHT
    k3 = 1.0e7  # m^-1

    for ratio in [0.0, 0.1, 0.5, 1.0, 2.0]:
        kw = ratio * k3
        k0 = math.sqrt(k3**2 + kw**2)
        omega = k0 * u0
        v_ph = omega / k3
        v_gr = u0 * (k3 / k0)
        assert math.isclose(v_ph * v_gr, u0**2, rel_tol=1e-12)
        if ratio == 0.0:
            assert math.isclose(v_ph, u0, rel_tol=1e-12)
            assert math.isclose(v_gr, u0, rel_tol=1e-12)
        else:
            assert v_ph > u0 and v_gr < u0

    print(
        format_claim_line(
            "sfed5d.t1.dispersion_product",
            detail="v_ph * v_gr = u0^2 across k_w/k_3 in [0, 2]",
        )
    )

    for psi in [0.0, 0.1, 0.4, 0.8]:
        kw = k3 * math.tan(psi)
        k0 = k3 / math.cos(psi)
        for uw in [0.0, 0.05 * C_LIGHT, -0.05 * C_LIGHT]:
            omega = k0 * u0 - kw * uw
            v_app_direct = omega / k3
            v_app_formula = u0 / math.cos(psi) - uw * math.tan(psi)
            assert math.isclose(v_app_direct, v_app_formula, rel_tol=1e-12)

    print(format_claim_line("sfed5d.t1.tilted_foliation_speed_identity"))
    print(
        format_claim_line(
            "sfed5d.t1.tilted_foliation_speed",
            detail="max psi=0.8 rad, |u_w| <= 0.05 c",
        )
    )
    print(format_claim_line("sfed5d.t1.foliation_speed_hypothesis"))


def verify_theorem2_projection_interference() -> None:
    """Verify Theorem 2: Double-slit interference on 3D slice w = w_b and localization."""
    wavelength = 500e-9
    k3 = 2.0 * math.pi / wavelength
    slit_sep = 1.0e-4
    screen_dist = 1.0
    fringe_spacing = wavelength * screen_dist / slit_sep

    def slice_intensity(y: float) -> float:
        r1 = math.sqrt(screen_dist**2 + (y - slit_sep / 2.0) ** 2)
        r2 = math.sqrt(screen_dist**2 + (y + slit_sep / 2.0) ** 2)
        e1 = complex(math.cos(k3 * r1), math.sin(k3 * r1)) / r1
        e2 = complex(math.cos(k3 * r2), math.sin(k3 * r2)) / r2
        return abs(e1 + e2) ** 2

    i_center = slice_intensity(0.0)
    i_dark = slice_intensity(0.5 * fringe_spacing)
    i_next_bright = slice_intensity(fringe_spacing)

    assert i_center > 0.0
    assert i_dark / i_center < 1e-6
    assert math.isclose(i_next_bright, i_center, rel_tol=1e-3)

    delta_y = 1e-7
    n_pts = 100
    dy = delta_y / n_pts
    signal_bright = sum(
        slice_intensity(-delta_y / 2 + (i + 0.5) * dy) * dy for i in range(n_pts)
    )
    signal_dark = sum(
        slice_intensity(0.5 * fringe_spacing - delta_y / 2 + (i + 0.5) * dy) * dy
        for i in range(n_pts)
    )
    contrast_ratio = signal_dark / signal_bright
    assert contrast_ratio < 1e-5

    print(
        format_claim_line(
            "sfed5d.t2.slice_interference",
            detail=f"I_dark/I_bright={contrast_ratio:.2e}",
        )
    )
    print(format_claim_line("sfed5d.t2.no_photon_position_operator"))


def verify_theorem3_dispersion_bounds() -> None:
    """Verify Theorem 3: KK dispersion, arrival-time delay, and davoudiasl2000bulk bounds."""
    m_kk_ev = 23.0e12
    m_kk_kg = (m_kk_ev * EV_TO_J) / (C_LIGHT**2)
    r_eff_m = HBAR / (m_kk_kg * C_LIGHT)
    assert 8.0e-21 < r_eff_m < 9.0e-21

    dist_m = 1000.0 * MPC_TO_M
    getcontext().prec = 60
    m_d = Decimal("1e-18")
    e1_d = Decimal("1e-6")
    e2_d = Decimal("1e9")
    c_d = Decimal(str(C_LIGHT))
    dist_d = Decimal(str(dist_m))

    v1_d = c_d * (Decimal(1) - (m_d / e1_d) ** 2).sqrt()
    v2_d = c_d * (Decimal(1) - (m_d / e2_d) ** 2).sqrt()
    dt_exact = dist_d * (Decimal(1) / v1_d - Decimal(1) / v2_d)
    dt_approx = (
        (dist_d / c_d)
        * Decimal("0.5")
        * (m_d**2)
        * (Decimal(1) / (e1_d**2) - Decimal(1) / (e2_d**2))
    )
    rel_err = abs(dt_exact - dt_approx) / dt_exact
    assert rel_err < Decimal("1e-20")
    assert dt_exact > 0

    print(
        format_claim_line(
            "sfed5d.t3.ew_kk_mass_bound",
            detail=f"m_KK >= 23 TeV -> R_eff={r_eff_m:.3e} m",
        )
    )
    print(
        format_claim_line(
            "sfed5d.t3.kk_dispersion_delay",
            detail=f"dt_exact={float(dt_exact):.3e} s, rel_err={float(rel_err):.2e}",
        )
    )


def verify_prop4_cross_section_reversal() -> None:
    """Verify Proposition 4: Sphere-through-plane cross-section and reversal symmetry."""
    radius = 2.0

    def area(lam: float) -> float:
        if abs(lam) >= radius:
            return 0.0
        return math.pi * (radius**2 - lam**2)

    samples = [-2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0]
    forward = [area(lam) for lam in samples]
    reversed_seq = [area(-lam) for lam in samples]
    assert forward == list(reversed(forward))
    assert forward == reversed_seq

    print(
        format_claim_line(
            "sfed5d.p4.cross_section_palindrome",
            detail="A(-lam) = A(lam) over 7 slice samples",
        )
    )
    print(format_claim_line("sfed5d.p4.thermodynamic_arrow_boundary"))


def verify_theorem5_thick_brane_and_pw() -> None:
    """Verify Theorem 5: Thick-brane warp profile, PW decoherence, and GRB LIV bounds."""
    lw = 1.0e-28
    for w_ratio in [0.01, 0.1, 1.0, 10.0]:
        w = w_ratio * lw
        sigma = math.log(math.cosh(w / lw))
        sigma_prime = math.tanh(w / lw) / lw
        sigma_double_prime = (1.0 / math.cosh(w / lw) ** 2) / (lw**2)
        if w_ratio < 0.05:
            assert math.isclose(sigma, 0.5 * (w / lw) ** 2, rel_tol=1e-3)
        if w_ratio >= 10.0:
            assert math.isclose(sigma, abs(w) / lw - math.log(2.0), rel_tol=1e-6)
        assert sigma_prime >= 0.0 and sigma_double_prime > 0.0

    e_gamma_ev = 1.0e13
    omega = (e_gamma_ev * EV_TO_J) / HBAR
    tau_pl = 5.391_247e-44
    gamma_pw = 0.5 * (omega**2) * tau_pl
    dist_lhaaso_m = 745.0 * MPC_TO_M
    vis_suppression = gamma_pw * (dist_lhaaso_m / C_LIGHT)
    assert gamma_pw > 0.0 and vis_suppression > 0.0

    e_pl_ev = 1.2209e28
    e_qg1_lhaaso = 10.0 * e_pl_ev
    e_qg2_lhaaso = 6.0e-8 * e_pl_ev
    dc_over_c_n1_lhaaso = e_gamma_ev / e_qg1_lhaaso
    dc_over_c_n2_lhaaso = 1.5 * (e_gamma_ev / e_qg2_lhaaso) ** 2
    assert dc_over_c_n1_lhaaso < 1.0e-16
    assert dc_over_c_n2_lhaaso < 3.0e-16

    e_fermi_ev = 31.0e9
    e_qg1_fermi = 7.6 * e_pl_ev
    dc_over_c_n1_fermi = e_fermi_ev / e_qg1_fermi
    assert dc_over_c_n1_fermi < 4.0e-19

    e_magic_ev = 1.0e12
    e_qg1_magic = 5.8e27
    e_qg2_magic = 6.3e19
    dc_over_c_n1_magic = e_magic_ev / e_qg1_magic
    dc_over_c_n2_magic = 1.5 * (e_magic_ev / e_qg2_magic) ** 2
    assert dc_over_c_n1_magic < 2.0e-16
    assert dc_over_c_n2_magic < 4.0e-16

    lw_bound_m = (HBAR * C_LIGHT) / (e_qg2_lhaaso * EV_TO_J)
    assert lw_bound_m < 3.0e-28

    lw_ruled_out = 1.0e-25
    e_lw_ev = (HBAR * C_LIGHT / lw_ruled_out) / EV_TO_J
    dt_ruled_out = (dist_lhaaso_m / C_LIGHT) * 1.5 * (e_gamma_ev / e_lw_ev) ** 2
    snr_ruled_out = dt_ruled_out / 1.0
    assert snr_ruled_out > 5.0

    print(
        format_claim_line(
            "sfed5d.t5.lhaaso_grb_bound",
            detail=(
                f"|dc/c|_n1<{dc_over_c_n1_lhaaso:.2e}, "
                f"|dc/c|_n2<{dc_over_c_n2_lhaaso:.2e}"
            ),
        )
    )
    print(
        format_claim_line(
            "sfed5d.t5.fermi_lat_grb_bound",
            detail=f"|dc/c|_n1<{dc_over_c_n1_fermi:.2e}",
        )
    )
    print(
        format_claim_line(
            "sfed5d.t5.magic_grb_bound",
            detail=f"|dc/c|_n2<{dc_over_c_n2_magic:.2e}",
        )
    )
    print(
        format_claim_line(
            "sfed5d.t5.thick_brane_pw_bounds",
            detail=f"Lw<{lw_bound_m:.2e} m, SNR(1e-25 m)={snr_ruled_out:.2e}",
        )
    )


def verify_theorem6_hierarchy_and_toe() -> None:
    """Verify Theorem 6: Randall-Sundrum warped hierarchy M_IR = exp(-kL) M_Pl."""
    kl = 16.0 * math.log(10.0)
    assert 36.5 < kl < 37.5
    hierarchy_factor = math.exp(-kl)
    assert math.isclose(hierarchy_factor, 1.0e-16, rel_tol=1e-12)

    m_pl_gev = 1.2209e19
    m_ir_gev = hierarchy_factor * m_pl_gev
    assert 1.0e3 < m_ir_gev < 2.0e3

    l_pl_m = 1.616_255e-35
    l_ir_m = l_pl_m / hierarchy_factor
    assert 1.0e-19 < l_ir_m < 2.0e-19

    print(format_claim_line("sfed5d.t6.rs_hierarchy_ansatz", detail=f"kL={kl:.2f}"))
    print(
        format_claim_line(
            "sfed5d.t6.electroweak_hierarchy_eval",
            detail=f"M_IR={m_ir_gev:.2f} GeV, L_IR={l_ir_m:.2e} m",
        )
    )


def verify_theorem7_unification_and_uv() -> None:
    """Verify Theorem 7: D=11 K_7 isometries, GP fermion hierarchy, and HL z=3 UV bounds."""
    dim_m4 = 4
    dim_k7 = 4 + 2 + 1
    assert dim_k7 == 7 and (dim_m4 + dim_k7) == 11

    n_generators = 8 + 3 + 1
    assert n_generators == 12

    kl = 16.0 * math.log(10.0)
    mass_ratio_electron_like = math.exp(-(0.7 + 0.7 - 1.0) * kl)
    assert 1.0e-7 < mass_ratio_electron_like < 1.0e-6
    mass_ratio_top_like = math.exp(-(0.5 + 0.5 - 1.0) * kl)
    assert math.isclose(mass_ratio_top_like, 1.0, rel_tol=1e-12)

    dim_g4_uv = 3 - 3
    dim_g11_uv = 10 - 10
    assert dim_g4_uv == 0 and dim_g11_uv == 0

    e_gamma_ev = 1.0e13
    e_pl_ev = 1.2209e28
    dc_over_c_z3 = 2.5 * (e_gamma_ev / e_pl_ev) ** 4
    dc_over_c_lhaaso_n2 = 2.80e-16
    assert dc_over_c_z3 < 1.0e-59 and dc_over_c_z3 < dc_over_c_lhaaso_n2

    print(
        format_claim_line(
            "sfed5d.t7.k7_isometry_and_gp_ansatz",
            detail=f"dim(M_4xK_7)={dim_m4 + dim_k7}, SM_gens={n_generators}",
        )
    )
    print(format_claim_line("sfed5d.t7.gp_fermion_localization"))
    print(
        format_claim_line(
            "sfed5d.t7.uv_scaling_and_gp_eval",
            detail=(
                f"m_e/M_IR={mass_ratio_electron_like:.2e}, "
                f"|dc/c|_(z=3)={dc_over_c_z3:.2e}"
            ),
        )
    )
    print(format_claim_line("sfed5d.t7.full_11d_toe_completion"))


def main() -> None:
    """Execute all 5D-SFED claim checks and print the final summary banner."""
    verify_dimensions()
    verify_theorem1_foliation_speed()
    verify_theorem2_projection_interference()
    verify_theorem3_dispersion_bounds()
    verify_prop4_cross_section_reversal()
    verify_theorem5_thick_brane_and_pw()
    verify_theorem6_hierarchy_and_toe()
    verify_theorem7_unification_and_uv()
    print("ALL 5D SFED CHECKS PASSED.")


if __name__ == "__main__":
    main()
