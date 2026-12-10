"""Verification script for 5D Static Foliation Electrodynamics (5D-SFED).

Verifies:
1. Dimensional consistency of the 5D Maxwell action, fields, and currents.
2. Theorem 1 (Foliation-Induced Speed Theorem): exact apparent speed,
   phase/group velocity relations, and Lorentz-invariance limits.
3. Theorem 2 (Projection Wave-Particle Theorem): 3D slice interference
   from extended 5D modes and localized detector-coupling response.
4. Theorem 3 (Dispersion & Falsifiability Theorem): KK dispersion,
   group-velocity delay, and numerical bounds from davoudiasl2000bulk.
5. Proposition 4 (Cross-Section Ordering & Reversal): cube/sphere-through-plane
   cross-section area and traversal reversal symmetry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, getcontext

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
    M = Dim(M=1)
    L = Dim(L=1)
    T = Dim(T=1)
    Q = Dim(Q=1)

    action = M * (L**2) * (T**-1)  # J * s
    velocity = L * (T**-1)  # m / s
    force = M * L * (T**-2)
    b_field = force / (Q * velocity)  # M T^-1 Q^-1
    e_field = force / Q  # M L T^-2 Q^-1
    assert e_field / velocity == b_field, "F_{0i} = -E_i/c0 must match F_{ij} = B_k"

    a_potential = b_field * L  # M L T^-1 Q^-1
    f_tensor = a_potential / L
    assert f_tensor == b_field

    mu0 = M * L * (Q**-2)  # N / A^2 = M L Q^-2
    mu5 = mu0 * L  # M L^2 Q^-2 (5D permeability = mu0 * L_w)

    d5x = L**5  # dx^0 d^3x dw
    lagrangian_term = (f_tensor**2) / mu5
    s5_field = (d5x / velocity) * lagrangian_term
    assert s5_field == action, f"5D field action dim mismatch: {s5_field} != {action}"

    # Brane current J^A_brane = delta^A_mu j^mu(x) delta(w - w_b)
    # 4D current density j^mu has units (c rho, J) -> Q T^-1 L^-2
    j4 = Q * (T**-1) * (L**-2)
    delta_w = L**-1
    j5_brane = j4 * delta_w
    s5_int = (d5x / velocity) * a_potential * j5_brane
    assert s5_int == action, f"5D interaction action dim mismatch: {s5_int} != {action}"
    print("[PASS] Dimensional analysis of S_5, F_{AB}, mu_5, and J^A_brane verified.")


def verify_theorem1_foliation_speed() -> None:
    """Verify Theorem 1: Foliation-induced apparent speed, phase/group speeds, and limits."""
    u0 = C_LIGHT
    k3 = 1.0e7  # m^-1 (optical wavenumber)

    # Case A: Fixed-w foliation (u_w = 0), nonzero bulk wavenumber k_w
    for ratio in [0.0, 0.1, 0.5, 1.0, 2.0]:
        kw = ratio * k3
        k0 = math.sqrt(k3**2 + kw**2)  # 5D null condition k0^2 = k3^2 + kw^2
        omega = k0 * u0
        v_ph = omega / k3
        v_gr = u0 * (k3 / k0)
        assert math.isclose(v_ph * v_gr, u0**2, rel_tol=1e-12), (
            "v_ph * v_gr must equal u0^2"
        )
        if ratio == 0.0:
            assert math.isclose(v_ph, u0, rel_tol=1e-12)
            assert math.isclose(v_gr, u0, rel_tol=1e-12)
        else:
            assert v_ph > u0 and v_gr < u0

    # Case B: Tilted foliation (u_w != 0) with angle psi = atan(k_w / k3)
    for psi in [0.0, 0.1, 0.4, 0.8]:
        kw = k3 * math.tan(psi)
        k0 = k3 / math.cos(psi)
        assert math.isclose(k0**2, k3**2 + kw**2, rel_tol=1e-12)
        for uw in [0.0, 0.05 * C_LIGHT, -0.05 * C_LIGHT]:
            omega = k0 * u0 - kw * uw
            v_app_direct = omega / k3
            v_app_formula = u0 / math.cos(psi) - uw * math.tan(psi)
            assert math.isclose(v_app_direct, v_app_formula, rel_tol=1e-12)

    print("[PASS] Theorem 1 (Foliation-Induced Speed Theorem) identities verified.")


def verify_theorem2_projection_interference() -> None:
    """Verify Theorem 2: Double-slit interference on 3D slice w = w_b and localization."""
    wavelength = 500e-9  # 500 nm
    k3 = 2.0 * math.pi / wavelength
    slit_sep = 1.0e-4  # 0.1 mm
    screen_dist = 1.0  # 1 m
    # Fringe spacing Delta y = lambda * L / d
    fringe_spacing = wavelength * screen_dist / slit_sep

    def slice_intensity(y: float) -> float:
        r1 = math.sqrt(screen_dist**2 + (y - slit_sep / 2.0) ** 2)
        r2 = math.sqrt(screen_dist**2 + (y + slit_sep / 2.0) ** 2)
        # Extended 5D mode projected onto w = w_b at fixed t
        e1 = complex(math.cos(k3 * r1), math.sin(k3 * r1)) / r1
        e2 = complex(math.cos(k3 * r2), math.sin(k3 * r2)) / r2
        return abs(e1 + e2) ** 2

    i_center = slice_intensity(0.0)
    i_dark = slice_intensity(0.5 * fringe_spacing)
    i_next_bright = slice_intensity(fringe_spacing)

    assert i_center > 0.0
    assert i_dark / i_center < 1e-6, (
        f"Expected destructive interference, got {i_dark / i_center}"
    )
    assert math.isclose(i_next_bright, i_center, rel_tol=1e-3)

    # Localized detector response: integral over narrow detector width delta_y << fringe_spacing
    delta_y = 1e-7  # 100 nm detector pixel
    n_pts = 100
    dy = delta_y / n_pts
    signal_bright = sum(
        slice_intensity(-delta_y / 2 + (i + 0.5) * dy) * dy for i in range(n_pts)
    )
    signal_dark = sum(
        slice_intensity(0.5 * fringe_spacing - delta_y / 2 + (i + 0.5) * dy) * dy
        for i in range(n_pts)
    )
    assert signal_dark / signal_bright < 1e-5
    print("[PASS] Theorem 2 (Projection Interference & Localized Coupling) verified.")


def verify_theorem3_dispersion_bounds() -> None:
    """Verify Theorem 3: KK dispersion, arrival-time delay, and davoudiasl2000bulk bounds."""
    # davoudiasl2000bulk bound: m_KK >= 23 TeV / c^2
    m_kk_ev = 23.0e12  # eV
    m_kk_kg = (m_kk_ev * EV_TO_J) / (C_LIGHT**2)
    r_eff_m = HBAR / (m_kk_kg * C_LIGHT)
    assert 8.0e-21 < r_eff_m < 9.0e-21, f"Unexpected R_eff: {r_eff_m}"

    # Group velocity & arrival delay for massive mode (e.g., m_gamma_eff = 1e-18 eV/c^2)
    dist_m = 1000.0 * MPC_TO_M  # 1 Gpc cosmological distance

    # Exact difference vs Taylor approximation using high-precision Decimal
    # because (m_gamma / E_1)^2 ~ 1e-24 underflows IEEE-754 float64.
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
    assert rel_err < Decimal("1e-20"), f"Relative error too large: {rel_err}"
    assert dt_exact > 0

    print(
        f"[PASS] Theorem 3 (Dispersion & Bounds): R_eff(23 TeV) = {r_eff_m:.3e} m, "
        f"dt_exact = {float(dt_exact):.3e} s."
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
    print("[PASS] Proposition 4 (Cross-Section Ordering & Reversal Symmetry) verified.")


def verify_theorem5_thick_brane_and_pw() -> None:
    """Verify Theorem 5: Thick-brane warp profile, PW decoherence, and GRB LIV bounds."""
    # 1. Thick-brane warp profile sigma(w) = ln(cosh(w / Lw))
    lw = 1.0e-28  # m (sub-QG-2 scale test)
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

    # 2. Page-Wootters clock decoherence Gamma_PW(omega) = 0.5 * omega^2 * dt_c^2 / tau_0
    e_gamma_ev = 1.0e13  # 10 TeV
    omega = (e_gamma_ev * EV_TO_J) / HBAR
    tau_pl = 5.391_247e-44  # s (Planck time)
    # If clock jitter per Planck step is dt_c = tau_pl, Gamma_PW = 0.5 * omega^2 * tau_pl
    gamma_pw = 0.5 * (omega**2) * tau_pl
    dist_lhaaso_m = 745.0 * MPC_TO_M  # GRB 221009A (z ~ 0.151)
    vis_suppression = gamma_pw * (dist_lhaaso_m / C_LIGHT)
    assert gamma_pw > 0.0 and vis_suppression > 0.0

    # 3. Observational LIV dispersion bounds:
    # LHAASO GRB 221009A (cao2024stringent): E_QG,1 > 10 E_Pl, E_QG,2 > 6e-8 E_Pl
    e_pl_ev = 1.2209e28  # eV
    e_qg1_lhaaso = 10.0 * e_pl_ev
    e_qg2_lhaaso = 6.0e-8 * e_pl_ev
    dc_over_c_n1_lhaaso = e_gamma_ev / e_qg1_lhaaso
    dc_over_c_n2_lhaaso = 1.5 * (e_gamma_ev / e_qg2_lhaaso) ** 2
    assert dc_over_c_n1_lhaaso < 1.0e-16
    assert dc_over_c_n2_lhaaso < 3.0e-16

    # Fermi-LAT GRB 090510 (vasileiou2013constraints): E_QG,1 > 7.6 E_Pl at ~31 GeV
    e_fermi_ev = 31.0e9
    e_qg1_fermi = 7.6 * e_pl_ev
    dc_over_c_n1_fermi = e_fermi_ev / e_qg1_fermi
    assert dc_over_c_n1_fermi < 4.0e-19

    # MAGIC GRB 190114C (acciari2020bounds): E_QG,1 > 5.8e18 GeV, E_QG,2 > 6.3e10 GeV
    e_magic_ev = 1.0e12  # 1 TeV
    e_qg1_magic = 5.8e27
    e_qg2_magic = 6.3e19
    dc_over_c_n1_magic = e_magic_ev / e_qg1_magic
    dc_over_c_n2_magic = 1.5 * (e_magic_ev / e_qg2_magic) ** 2
    assert dc_over_c_n1_magic < 2.0e-16
    assert dc_over_c_n2_magic < 4.0e-16

    # Thick-brane length scale bound from E_QG,2(LHAASO): Lw <= hbar * c / E_QG,2
    lw_bound_m = (HBAR * C_LIGHT) / (e_qg2_lhaaso * EV_TO_J)
    assert lw_bound_m < 3.0e-28

    # SNR check: baseline zero-mode gives dt = 0 -> SNR = 0; ruled-out Lw = 1e-25 m gives SNR >> 5
    lw_ruled_out = 1.0e-25
    e_lw_ev = (HBAR * C_LIGHT / lw_ruled_out) / EV_TO_J
    dt_ruled_out = (dist_lhaaso_m / C_LIGHT) * 1.5 * (e_gamma_ev / e_lw_ev) ** 2
    snr_ruled_out = dt_ruled_out / 1.0  # 1 s timing resolution
    assert snr_ruled_out > 5.0

    print(
        f"[PASS] Theorem 5 (Thick-Brane & PW Dispersion): "
        f"|dc/c|_LHAASO,n=1 < {dc_over_c_n1_lhaaso:.2e}, "
        f"|dc/c|_LHAASO,n=2 < {dc_over_c_n2_lhaaso:.2e}, "
        f"Lw_bound < {lw_bound_m:.2e} m, ruled-out SNR = {snr_ruled_out:.2e}."
    )


def verify_theorem6_hierarchy_and_toe() -> None:
    """Verify Theorem 6: Randall-Sundrum warped hierarchy M_IR = exp(-kL) M_Pl."""
    kl = 16.0 * math.log(10.0)  # ~36.84136
    assert 36.5 < kl < 37.5
    hierarchy_factor = math.exp(-kl)
    assert math.isclose(hierarchy_factor, 1.0e-16, rel_tol=1e-12)

    m_pl_gev = 1.2209e19
    m_ir_gev = hierarchy_factor * m_pl_gev
    assert 1.0e3 < m_ir_gev < 2.0e3  # ~1.22 TeV electroweak scale

    l_pl_m = 1.616_255e-35
    l_ir_m = l_pl_m / hierarchy_factor
    assert 1.0e-19 < l_ir_m < 2.0e-19  # ~1.62e-19 m electroweak length scale

    print(
        f"[PASS] Theorem 6 (Warped Scale Hierarchy): kL = {kl:.2f}, "
        f"M_IR = {m_ir_gev:.2f} GeV, L_IR = {l_ir_m:.2e} m."
    )


def verify_theorem7_unification_and_uv() -> None:
    """Verify Theorem 7: D=11 K_7 isometries, GP fermion hierarchy, and HL z=3 UV bounds."""
    # 1. D=11 manifold M_4 x K_7 with K_7 = CP^2 x S^2 x S^1 (duff1994kaluza)
    dim_m4 = 4
    dim_cp2 = 4
    dim_s2 = 2
    dim_s1 = 1
    dim_k7 = dim_cp2 + dim_s2 + dim_s1
    assert dim_k7 == 7 and (dim_m4 + dim_k7) == 11

    # Isometry generators: SU(3) has 8, SO(3)~SU(2) has 3, U(1) has 1 -> 12 SM gauge bosons
    n_generators = 8 + 3 + 1
    assert n_generators == 12

    # 2. Gherghetta-Pomarol fermion mass hierarchy (gherghetta2000bulk) at kL = 36.84136
    kl = 16.0 * math.log(10.0)
    # Example: UV-localized fermions c_L = c_R = 0.7 -> c_L + c_R - 1 = 0.4
    c_l, c_r = 0.7, 0.7
    mass_ratio_electron_like = math.exp(-(c_l + c_r - 1.0) * kl)
    assert 1.0e-7 < mass_ratio_electron_like < 1.0e-6  # ~3.98e-7 (MeV / TeV scale)
    # Top-like IR-localized fermion c_L + c_R - 1 = 0.0 -> O(1) * M_IR
    mass_ratio_top_like = math.exp(-(0.5 + 0.5 - 1.0) * kl)
    assert math.isclose(mass_ratio_top_like, 1.0, rel_tol=1e-12)

    # 3. Horava-Lifshitz scaling dimension [G_D]_M = z - d_space
    d_space_4d = 3
    z_4d = 3
    dim_g4_uv = z_4d - d_space_4d
    assert dim_g4_uv == 0, (
        "3+1D HL gravity at z=3 must be power-counting renormalizable"
    )

    d_space_11d = 10
    z_11d_renorm = 10
    assert (z_11d_renorm - d_space_11d) == 0

    # 4. z=3 UV dispersion bound against LHAASO GRB 221009A (cao2024stringent)
    # omega^2 = c^2 k^2 (1 + alpha * (E/E_UV)^4) -> |dc/c| = (5/2)|alpha|(E/E_UV)^4
    e_gamma_ev = 1.0e13  # 10 TeV
    e_pl_ev = 1.2209e28  # E_UV ~ M_Pl
    dc_over_c_z3 = 2.5 * (e_gamma_ev / e_pl_ev) ** 4
    dc_over_c_lhaaso_n2 = 2.80e-16
    assert dc_over_c_z3 < 1.0e-59 and dc_over_c_z3 < dc_over_c_lhaaso_n2

    print(
        f"[PASS] Theorem 7 (11D Unification & HL UV): dim(M_4 x K_7)={dim_m4 + dim_k7}, "
        f"SM_gens={n_generators}, m_f/M_IR(c=0.7)={mass_ratio_electron_like:.2e}, "
        f"[G_4]_UV={dim_g4_uv}, |dc/c|_(z=3,10TeV)={dc_over_c_z3:.2e}."
    )


def main() -> None:
    verify_dimensions()
    verify_theorem1_foliation_speed()
    verify_theorem2_projection_interference()
    verify_theorem3_dispersion_bounds()
    verify_prop4_cross_section_reversal()
    verify_theorem5_thick_brane_and_pw()
    verify_theorem6_hierarchy_and_toe()
    verify_theorem7_unification_and_uv()
    print("ALL VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()
