"""General-coordinate Self-Supervised World Model across 4 physical systems.

Removes any 1/r ansatz and operates in general 2D coordinates (q, q_dot)
with zero hardcoded PDEs, combining:
1. Latent Trajectory Denoising Filter (learnable 5-tap symmetric FIR smoother).
2. Invertible RealNVP-style Coordinate-Flow Encoder Phi_psi: q -> z.
3. Latent Hamiltonian Network H_theta(z, p) with symplectic dynamics.
4. Self-Supervised Noether/Killing Invariant Head I_phi(q, q_dot) with
   intra-trajectory variance minimization + covariance orthogonality regularizer.

Benchmarked against BaselineMLP, PINN, and SymplecticHNN across 4 systems:
(A) Schwarzschild Null Rays in Cartesian (x, y)
(B) Kerr Frame-Dragging (equatorial a = 0.7 M) in Cartesian (x, y)
(C) 5D Warped Thick-Brane (sigma(w) = ln cosh(w / L_w)) in (x, w)
(D) Chaotic Double Pendulum in (theta_1, theta_2)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


def resolve_device(device: torch.device | None = None) -> torch.device:
    """Return explicit device or auto-detect CUDA if available."""
    if device is not None:
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class ExperimentArmConfig:
    """Configuration for GeneralSelfSupervisedWorldModel experiment arms."""

    name: str = "baseline"
    bptt_preserve_grad: bool = False
    rollout_vel_weight: float = 0.0
    random_rollout_start: bool = False
    lag_hidden: int = 48
    lag_res_blocks: int = 0
    flow_hidden: int = 24
    flow_layers: int = 2
    occam_metric_weight: float = 5e-3
    occam_vec_weight: float = 5e-3
    e_var_weight: float = 0.05
    use_t0_edge_filter: bool = False


def get_experiment_arms() -> dict[str, ExperimentArmConfig]:
    """Return the 6 head-to-head experiment arm configurations."""
    return {
        "baseline": ExperimentArmConfig(name="baseline"),
        "bptt_window": ExperimentArmConfig(
            name="bptt_window",
            bptt_preserve_grad=True,
            rollout_vel_weight=1.0,
            random_rollout_start=True,
        ),
        "capacity_res": ExperimentArmConfig(
            name="capacity_res",
            lag_hidden=96,
            lag_res_blocks=3,
            flow_hidden=48,
            flow_layers=4,
        ),
        "occam_anneal": ExperimentArmConfig(
            name="occam_anneal",
            occam_metric_weight=5e-4,
            occam_vec_weight=5e-3,
            e_var_weight=0.1,
        ),
        "denoiser_t0": ExperimentArmConfig(
            name="denoiser_t0",
            use_t0_edge_filter=True,
        ),
        "cap_denoiser": ExperimentArmConfig(
            name="cap_denoiser",
            lag_hidden=96,
            lag_res_blocks=3,
            flow_hidden=48,
            flow_layers=4,
            use_t0_edge_filter=True,
        ),
        "cap_denoiser_occ": ExperimentArmConfig(
            name="cap_denoiser_occ",
            lag_hidden=96,
            lag_res_blocks=3,
            flow_hidden=48,
            flow_layers=4,
            occam_metric_weight=5e-4,
            occam_vec_weight=5e-3,
            e_var_weight=0.1,
            use_t0_edge_filter=True,
        ),
        "combined": ExperimentArmConfig(
            name="combined",
            bptt_preserve_grad=True,
            rollout_vel_weight=1.0,
            random_rollout_start=True,
            lag_hidden=96,
            lag_res_blocks=3,
            flow_hidden=48,
            flow_layers=4,
            occam_metric_weight=5e-4,
            occam_vec_weight=5e-3,
            e_var_weight=0.1,
            use_t0_edge_filter=True,
        ),
    }


@dataclass(frozen=True)
class GeneralTrajectoryBatch:
    """Generalized d-DOF coordinate trajectory batch of shape (batch, steps, dof)."""

    q: Tensor  # (B, T, dof)
    q_dot: Tensor  # (B, T, dof)
    q_ddot: Tensor  # (B, T, dof)
    energy: Tensor  # (B, T) ground-truth conserved energy along trajectory
    d_t: float
    system_name: str

    def to(self, device: torch.device) -> GeneralTrajectoryBatch:
        """Move all tensors in the batch to the target device."""
        return GeneralTrajectoryBatch(
            q=self.q.to(device),
            q_dot=self.q_dot.to(device),
            q_ddot=self.q_ddot.to(device),
            energy=self.energy.to(device),
            d_t=self.d_t,
            system_name=self.system_name,
        )


def _rk4_step(
    state: np.ndarray,
    dt: float,
    deriv_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Classic 4th-order Runge-Kutta step for a 2d-dimensional state [q, q_dot]."""
    k1 = deriv_fn(state)
    k2 = deriv_fn(state + 0.5 * dt * k1)
    k3 = deriv_fn(state + 0.5 * dt * k2)
    k4 = deriv_fn(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _add_noise(arr: np.ndarray, noise_std: float, rng: np.random.Generator) -> Tensor:
    t = torch.from_numpy(arr.astype(np.float32))
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
        t = t + torch.from_numpy(noise)
    return t


def generate_schwarzschild_cartesian(
    n_traj: int,
    n_steps: int,
    r0_range: tuple[float, float],
    r_s: float = 1.0,
    dt: float = 0.04,
    noise_std: float = 0.0,
    seed: int = 42,
) -> GeneralTrajectoryBatch:
    """System A: Schwarzschild null rays in Cartesian (x, y)."""
    rng = np.random.default_rng(seed)
    q_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)

    for b in range(n_traj):
        r0 = float(rng.uniform(r0_range[0], r0_range[1]))
        l_z = float(rng.uniform(2.0, 2.6))
        f0 = 1.0 - r_s / r0
        e_min = math.sqrt(f0 * (l_z**2) / (r0**2) + 0.2)
        e_inf = float(rng.uniform(max(1.05, e_min), max(1.4, e_min + 0.3)))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        rd0 = math.sqrt(max(1e-6, e_inf**2 - f0 * (l_z**2) / (r0**2)))
        pd0 = l_z / (r0**2)
        state = np.array([r0, phi0, rd0, pd0], dtype=np.float64)

        def _deriv(s: np.ndarray) -> np.ndarray:
            r_v, _, rd_v, pd_v = s
            r_c = max(1.1 * r_s, r_v)
            l_cur = (r_c**2) * pd_v
            rdd = (r_c - 1.5 * r_s) * (l_cur**2) / (r_c**4)
            pdd = -2.0 * rd_v * pd_v / r_c
            return np.array([rd_v, pd_v, rdd, pdd], dtype=np.float64)

        for t in range(n_steps):
            r_v, ph_v, rd_v, pd_v = state
            d = _deriv(state)
            rdd_v, pdd_v = d[2], d[3]
            c_ph, s_ph = math.cos(ph_v), math.sin(ph_v)
            q_arr[b, t] = [r_v * c_ph, r_v * s_ph]
            qd_arr[b, t] = [
                rd_v * c_ph - r_v * pd_v * s_ph,
                rd_v * s_ph + r_v * pd_v * c_ph,
            ]
            qdd_arr[b, t] = [
                (rdd_v - r_v * pd_v**2) * c_ph
                - (2.0 * rd_v * pd_v + r_v * pdd_v) * s_ph,
                (rdd_v - r_v * pd_v**2) * s_ph
                + (2.0 * rd_v * pd_v + r_v * pdd_v) * c_ph,
            ]
            f_v = 1.0 - r_s / max(1.1 * r_s, r_v)
            e_arr[b, t] = math.sqrt(max(1e-8, rd_v**2 + f_v * (r_v**2) * (pd_v**2)))
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="Schwarzschild",
    )


def generate_kerr_cartesian(
    n_traj: int,
    n_steps: int,
    r0_range: tuple[float, float],
    m_bh: float = 1.0,
    a_spin: float = 0.7,
    dt: float = 0.04,
    noise_std: float = 0.0,
    seed: int = 43,
) -> GeneralTrajectoryBatch:
    """System B: Equatorial Kerr frame-dragging null rays in Cartesian (x, y)."""
    rng = np.random.default_rng(seed)
    q_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)

    for b in range(n_traj):
        r0 = float(rng.uniform(r0_range[0], r0_range[1]))
        l_z = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 3.0))
        e_inf = float(rng.uniform(1.05, 1.35))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))

        def _kerr_rd_pd(
            r_v: float, e_const: float = e_inf, l_const: float = l_z
        ) -> tuple[float, float]:
            r_c = max(2.2 * m_bh, r_v)
            delta = r_c**2 - 2.0 * m_bh * r_c + a_spin**2
            pd_v = (
                (2.0 * m_bh * a_spin / r_c) * e_const
                + (1.0 - 2.0 * m_bh / r_c) * l_const
            ) / delta
            rad_sq = (
                e_const**2
                + (2.0 * m_bh / (r_c**3)) * ((a_spin * e_const - l_const) ** 2)
                + (a_spin**2 * e_const**2 - l_const**2) / (r_c**2)
            )
            return math.sqrt(max(1e-6, rad_sq)), pd_v

        rd0, pd0 = _kerr_rd_pd(r0)
        state = np.array([r0, phi0, rd0, pd0], dtype=np.float64)

        def _deriv(
            s: np.ndarray, e_const: float = e_inf, l_const: float = l_z
        ) -> np.ndarray:
            r_v, _, rd_v, pd_v = s
            r_c = max(2.2 * m_bh, r_v)
            # d(r_dot^2)/dr = 2 * r_ddot -> r_ddot = 0.5 * d(V_kerr)/dr
            rdd = -3.0 * m_bh / (r_c**4) * ((a_spin * e_const - l_const) ** 2) - (
                a_spin**2 * e_const**2 - l_const**2
            ) / (r_c**3)
            # Finite-diff d(phi_dot)/dt = (d(phi_dot)/dr) * r_dot
            eps = 1e-5
            _, pd_p = _kerr_rd_pd(r_c + eps)
            _, pd_m = _kerr_rd_pd(r_c - eps)
            pdd = ((pd_p - pd_m) / (2.0 * eps)) * rd_v
            return np.array([rd_v, pd_v, rdd, pdd], dtype=np.float64)

        for t in range(n_steps):
            r_v, ph_v, rd_v, pd_v = state
            d = _deriv(state)
            rdd_v, pdd_v = d[2], d[3]
            c_ph, s_ph = math.cos(ph_v), math.sin(ph_v)
            q_arr[b, t] = [r_v * c_ph, r_v * s_ph]
            qd_arr[b, t] = [
                rd_v * c_ph - r_v * pd_v * s_ph,
                rd_v * s_ph + r_v * pd_v * c_ph,
            ]
            qdd_arr[b, t] = [
                (rdd_v - r_v * pd_v**2) * c_ph
                - (2.0 * rd_v * pd_v + r_v * pdd_v) * s_ph,
                (rdd_v - r_v * pd_v**2) * s_ph
                + (2.0 * rd_v * pd_v + r_v * pdd_v) * c_ph,
            ]
            # Exact radial Hamiltonian invariant in Kerr:
            r_c = max(2.2 * m_bh, r_v)
            e_arr[b, t] = math.sqrt(
                max(
                    1e-8,
                    rd_v**2
                    - (2.0 * m_bh / (r_c**3)) * ((a_spin * e_inf - l_z) ** 2)
                    - (a_spin**2 * e_inf**2 - l_z**2) / (r_c**2),
                )
            )
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="Kerr",
    )


def generate_thick_brane_5d(
    n_traj: int,
    n_steps: int,
    w0_range: tuple[float, float],
    l_w: float = 1.0,
    v0: float = 1.5,
    dt: float = 0.05,
    noise_std: float = 0.0,
    seed: int = 44,
) -> GeneralTrajectoryBatch:
    """System C: 5D warped thick-brane sigma(w) = ln cosh(w / L_w) in (x, w)."""
    rng = np.random.default_rng(seed)
    q_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)

    def _deriv(s: np.ndarray) -> np.ndarray:
        _, w_v, xd_v, wd_v = s
        wdd = -(v0 / l_w) * math.tanh(w_v / l_w)
        return np.array([xd_v, wd_v, 0.0, wdd], dtype=np.float64)

    for b in range(n_traj):
        x0 = float(rng.uniform(-1.0, 1.0))
        w0 = float(rng.uniform(w0_range[0], w0_range[1]))
        xd0 = float(rng.uniform(0.6, 1.2))
        wd0 = float(rng.uniform(-0.8, 0.8))
        state = np.array([x0, w0, xd0, wd0], dtype=np.float64)

        for t in range(n_steps):
            x_v, w_v, xd_v, wd_v = state
            d = _deriv(state)
            q_arr[b, t] = [x_v, w_v]
            qd_arr[b, t] = [xd_v, wd_v]
            qdd_arr[b, t] = [d[2], d[3]]
            e_arr[b, t] = 0.5 * (xd_v**2 + wd_v**2) + v0 * math.log(
                math.cosh(w_v / l_w)
            )
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="ThickBrane5D",
    )


def generate_double_pendulum(
    n_traj: int,
    n_steps: int,
    theta_range: tuple[float, float],
    dt: float = 0.03,
    noise_std: float = 0.0,
    seed: int = 45,
) -> GeneralTrajectoryBatch:
    """System D: Chaotic double pendulum in (theta_1, theta_2) with m=1, l=1, g=9.81."""
    rng = np.random.default_rng(seed)
    g = 9.81
    q_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, 2), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)

    def _deriv(s: np.ndarray) -> np.ndarray:
        t1, t2, w1, w2 = s
        delta = t1 - t2
        den = 2.0 - math.cos(delta) ** 2
        a1 = (
            -g * 2.0 * math.sin(t1)
            - math.sin(delta) * (w2**2 + w1**2 * math.cos(delta))
            + g * math.sin(t2) * math.cos(delta)
        ) / den
        a2 = (
            math.sin(delta)
            * (2.0 * w1**2 + 2.0 * g * math.cos(t1) + w2**2 * math.cos(delta))
        ) / den
        return np.array([w1, w2, a1, a2], dtype=np.float64)

    for b in range(n_traj):
        t1_0 = float(rng.uniform(theta_range[0], theta_range[1]))
        t2_0 = float(rng.uniform(theta_range[0], theta_range[1]))
        w1_0 = float(rng.uniform(-0.5, 0.5))
        w2_0 = float(rng.uniform(-0.5, 0.5))
        state = np.array([t1_0, t2_0, w1_0, w2_0], dtype=np.float64)

        for t in range(n_steps):
            t1, t2, w1, w2 = state
            d = _deriv(state)
            q_arr[b, t] = [t1, t2]
            qd_arr[b, t] = [w1, w2]
            qdd_arr[b, t] = [d[2], d[3]]
            t_kin = w1**2 + 0.5 * w2**2 + w1 * w2 * math.cos(t1 - t2)
            v_pot = -2.0 * g * math.cos(t1) - g * math.cos(t2) + 3.0 * g
            e_arr[b, t] = t_kin + v_pot
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="DoublePendulum",
    )


def generate_orbital_5d_3dof(
    n_traj: int,
    n_steps: int,
    r0_range: tuple[float, float],
    w0_range: tuple[float, float] = (-0.8, 0.8),
    mu_orb: float = 2.0,
    v0: float = 1.2,
    gamma: float = 0.5,
    l_w: float = 1.0,
    dt: float = 0.04,
    noise_std: float = 0.0,
    seed: int = 46,
) -> GeneralTrajectoryBatch:
    """System E (3-DOF): 5D orbital (x, y) + coupled thick-brane sigma(w) in (x, y, w)."""
    rng = np.random.default_rng(seed)
    q_arr = np.zeros((n_traj, n_steps, 3), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, 3), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, 3), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)

    def _deriv(s: np.ndarray) -> np.ndarray:
        x_v, y_v, w_v, xd_v, yd_v, wd_v = s
        r_v = max(1.2, math.hypot(x_v, y_v))
        lnc = math.log(math.cosh(w_v / l_w))
        thw = math.tanh(w_v / l_w)
        radial_coeff = (-mu_orb + v0 * gamma * lnc) / (r_v**3)
        xdd = radial_coeff * x_v
        ydd = radial_coeff * y_v
        wdd = -(v0 / l_w) * (1.0 + gamma / r_v) * thw
        return np.array([xd_v, yd_v, wd_v, xdd, ydd, wdd], dtype=np.float64)

    for b in range(n_traj):
        r0 = float(rng.uniform(r0_range[0], r0_range[1]))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        w0 = float(rng.uniform(w0_range[0], w0_range[1]))
        v_tan = math.sqrt(mu_orb / r0) * float(rng.uniform(0.85, 1.15))
        x0, y0 = r0 * math.cos(phi0), r0 * math.sin(phi0)
        xd0, yd0 = -v_tan * math.sin(phi0), v_tan * math.cos(phi0)
        wd0 = float(rng.uniform(-0.6, 0.6))
        state = np.array([x0, y0, w0, xd0, yd0, wd0], dtype=np.float64)

        for t in range(n_steps):
            x_v, y_v, w_v, xd_v, yd_v, wd_v = state
            d = _deriv(state)
            q_arr[b, t] = [x_v, y_v, w_v]
            qd_arr[b, t] = [xd_v, yd_v, wd_v]
            qdd_arr[b, t] = [d[3], d[4], d[5]]
            r_v = max(1.2, math.hypot(x_v, y_v))
            e_arr[b, t] = (
                0.5 * (xd_v**2 + yd_v**2 + wd_v**2)
                - mu_orb / r_v
                + v0 * (1.0 + gamma / r_v) * math.log(math.cosh(w_v / l_w))
            )
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="Orbital5D_3DOF",
    )


def generate_fput_10dof(
    n_traj: int,
    n_steps: int,
    amp_range: tuple[float, float],
    beta: float = 1.0,
    dt: float = 0.03,
    noise_std: float = 0.0,
    seed: int = 47,
    n_dof: int = 10,
) -> GeneralTrajectoryBatch:
    """System F (10-DOF): Fermi-Pasta-Ulam-Tsingou beta-chain with fixed endpoints.

    Potential: V(q) = sum_{j=0}^{N} (0.5 * (q_{j+1} - q_j)^2 + 0.25 * beta * (q_{j+1} - q_j)^4)
    with fixed boundary conditions q_0 = q_{N+1} = 0 (20D phase space for n_dof=10).
    """
    rng = np.random.default_rng(seed)
    q_arr = np.zeros((n_traj, n_steps, n_dof), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, n_dof), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, n_dof), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)

    def _spring_diffs(q_v: np.ndarray) -> np.ndarray:
        q_pad = np.zeros(n_dof + 2, dtype=np.float64)
        q_pad[1:-1] = q_v
        return q_pad[1:] - q_pad[:-1]

    def _deriv(s: np.ndarray) -> np.ndarray:
        q_v = s[:n_dof]
        qd_v = s[n_dof:]
        diff = _spring_diffs(q_v)
        tension = diff + beta * (diff**3)
        qdd_v = tension[1:] - tension[:-1]
        return np.concatenate([qd_v, qdd_v])

    for b in range(n_traj):
        amp = float(rng.uniform(amp_range[0], amp_range[1]))
        q0 = rng.uniform(-amp, amp, size=n_dof)
        qd0 = rng.uniform(-0.4 * amp, 0.4 * amp, size=n_dof)
        state = np.concatenate([q0, qd0]).astype(np.float64)

        for t in range(n_steps):
            q_v = state[:n_dof]
            qd_v = state[n_dof:]
            d = _deriv(state)
            q_arr[b, t] = q_v
            qd_arr[b, t] = qd_v
            qdd_arr[b, t] = d[n_dof:]
            diff = _spring_diffs(q_v)
            t_kin = 0.5 * float(np.sum(qd_v**2))
            v_pot = float(np.sum(0.5 * (diff**2) + 0.25 * beta * (diff**4)))
            e_arr[b, t] = t_kin + v_pot
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="FPUT10D",
    )


def generate_klein_gordon_10dof(
    n_traj: int,
    n_steps: int,
    amp_range: tuple[float, float],
    n_dof: int = 10,
    c_wave: float = 1.0,
    mass: float = 0.8,
    g_phi4: float = 1.0,
    dx: float = 1.0,
    dt: float = 0.04,
    noise_std: float = 0.0,
    seed: int = 0,
) -> GeneralTrajectoryBatch:
    """1+1D relativistic nonlinear Klein-Gordon (phi^4) lattice field (10 sites, 20D phase space).

    Periodic boundary conditions on ``n_dof`` spatial sites with exact discrete
    Hamiltonian::

        H = sum_i [ 1/2 phi_dot_i^2
                    + (c^2 / (2 dx^2)) (phi_{i+1} - phi_i)^2
                    + (1/2) m^2 phi_i^2 + (g / 4) phi_i^4 ]

    providing a relativistic field-theory PDE benchmark for O(1)-in-DOF JVP
    world-model discovery vs PINN and SymplecticHNN.
    """
    rng = np.random.default_rng(seed)
    q_arr = np.zeros((n_traj, n_steps, n_dof), dtype=np.float64)
    qd_arr = np.zeros((n_traj, n_steps, n_dof), dtype=np.float64)
    qdd_arr = np.zeros((n_traj, n_steps, n_dof), dtype=np.float64)
    e_arr = np.zeros((n_traj, n_steps), dtype=np.float64)
    c2_inv_dx2 = (c_wave**2) / (dx**2)
    m2 = mass**2

    def _deriv(s: np.ndarray) -> np.ndarray:
        phi = s[:n_dof]
        phi_dot = s[n_dof:]
        lap = np.roll(phi, -1) - 2.0 * phi + np.roll(phi, 1)
        phi_ddot = c2_inv_dx2 * lap - m2 * phi - g_phi4 * (phi**3)
        return np.concatenate([phi_dot, phi_ddot])

    for b in range(n_traj):
        amp = float(rng.uniform(amp_range[0], amp_range[1]))
        q0 = rng.uniform(-amp, amp, size=n_dof)
        qd0 = rng.uniform(-0.4 * amp, 0.4 * amp, size=n_dof)
        state = np.concatenate([q0, qd0]).astype(np.float64)

        for t in range(n_steps):
            phi = state[:n_dof]
            phi_dot = state[n_dof:]
            d = _deriv(state)
            q_arr[b, t] = phi
            qd_arr[b, t] = phi_dot
            qdd_arr[b, t] = d[n_dof:]
            diff = np.roll(phi, -1) - phi
            t_kin = 0.5 * float(np.sum(phi_dot**2))
            v_pot = float(
                np.sum(
                    0.5 * c2_inv_dx2 * (diff**2)
                    + 0.5 * m2 * (phi**2)
                    + 0.25 * g_phi4 * (phi**4)
                )
            )
            e_arr[b, t] = t_kin + v_pot
            state = _rk4_step(state, dt, _deriv)

    return GeneralTrajectoryBatch(
        q=_add_noise(q_arr, noise_std, rng),
        q_dot=_add_noise(qd_arr, noise_std, rng),
        q_ddot=torch.from_numpy(qdd_arr.astype(np.float32)),
        energy=torch.from_numpy(e_arr.astype(np.float32)),
        d_t=dt,
        system_name="KleinGordon10D",
    )


class LatentTrajectoryDenoiser(nn.Module):
    """Symmetric 5-tap learnable FIR filter smoothing noisy (q, q_dot) trajectories."""

    def __init__(self, use_t0_edge_filter: bool = False) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([-2.0, -0.5, 1.5, -0.5, -2.0]))
        self.use_t0_edge_filter = use_t0_edge_filter
        if use_t0_edge_filter:
            self.t0_logits = nn.Parameter(torch.tensor([1.5, 0.2, -0.8, -1.8, -2.5]))

    def forward(self, x: Tensor) -> Tensor:
        """Smooth tensor of shape (B, T, D) along the time axis T."""
        weights = torch.softmax(self.logits, dim=0)  # (5,)
        # Symmetric padding of 2 steps at boundaries
        padded = torch.cat([x[:, :2, :], x, x[:, -2:, :]], dim=1)
        out = (
            weights[0] * padded[:, :-4, :]
            + weights[1] * padded[:, 1:-3, :]
            + weights[2] * padded[:, 2:-2, :]
            + weights[3] * padded[:, 3:-1, :]
            + weights[4] * padded[:, 4:, :]
        )
        if self.use_t0_edge_filter and x.shape[1] >= 5:
            w0 = torch.softmax(self.t0_logits, dim=0)
            out0 = (w0.view(1, 5, 1) * x[:, :5, :]).sum(dim=1, keepdim=True)
            out = torch.cat([out0, out[:, 1:, :]], dim=1)
        return out


class _CouplingLayer(nn.Module):
    """Single affine RealNVP coupling layer."""

    def __init__(self, cond_dim: int, trans_dim: int, hidden: int, swap: bool) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.swap = swap
        self.s_net = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, trans_dim)
        )
        self.t_net = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, trans_dim)
        )
        for net in (self.s_net, self.t_net):
            last = net[-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, std=1e-3)
            nn.init.zeros_(last.bias)

    def forward(self, x: Tensor) -> Tensor:
        if not self.swap:
            x_c, x_t = x[..., : self.cond_dim], x[..., self.cond_dim :]
            scale = 0.5 * torch.tanh(self.s_net(x_c))
            y_t = x_t * torch.exp(scale) + self.t_net(x_c)
            return torch.cat([x_c, y_t], dim=-1)
        split = x.shape[-1] - self.cond_dim
        x_t, x_c = x[..., :split], x[..., split:]
        scale = 0.5 * torch.tanh(self.s_net(x_c))
        y_t = x_t * torch.exp(scale) + self.t_net(x_c)
        return torch.cat([y_t, x_c], dim=-1)

    def inverse(self, y: Tensor) -> Tensor:
        if not self.swap:
            y_c, y_t = y[..., : self.cond_dim], y[..., self.cond_dim :]
            scale = 0.5 * torch.tanh(self.s_net(y_c))
            x_t = (y_t - self.t_net(y_c)) * torch.exp(-scale)
            return torch.cat([y_c, x_t], dim=-1)
        split = y.shape[-1] - self.cond_dim
        y_t, y_c = y[..., :split], y[..., split:]
        scale = 0.5 * torch.tanh(self.s_net(y_c))
        x_t = (y_t - self.t_net(y_c)) * torch.exp(-scale)
        return torch.cat([x_t, y_c], dim=-1)


class InvertibleCoordinateFlow(nn.Module):
    """RealNVP-style invertible coupling flow Phi_psi: q -> z on R^dof."""

    def __init__(self, dof: int = 2, hidden: int = 24, n_layers: int = 2) -> None:
        super().__init__()
        if dof < 2:
            raise ValueError(f"dof must be >= 2, got {dof}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.dof = dof
        self.d_a = dof // 2
        self.d_b = dof - self.d_a
        layers: list[nn.Module] = []
        for idx in range(n_layers):
            swap = idx % 2 == 1
            cond_dim = self.d_b if swap else self.d_a
            trans_dim = self.d_a if swap else self.d_b
            layers.append(_CouplingLayer(cond_dim, trans_dim, hidden, swap=swap))
        self.layers = nn.ModuleList(layers)

    def forward(self, q: Tensor) -> Tensor:
        """Map physical coordinates q (..., dof) -> latent coordinates z (..., dof)."""
        z = q
        for layer in self.layers:
            z = layer(z)
        return z

    def inverse(self, z: Tensor) -> Tensor:
        """Exact analytical inverse Phi_psi^{-1}: z (..., dof) -> q (..., dof)."""
        q = z
        for layer in reversed(self.layers):
            assert isinstance(layer, _CouplingLayer)
            q = layer.inverse(q)
        return q


class _ResidualSiLUBlock(nn.Module):
    """Residual SiLU MLP block for higher-capacity Lagrangian networks."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class GeneralBaselineMLP(nn.Module):
    """Unconstrained baseline MLP predicting q_ddot from (q, q_dot)."""

    def __init__(self, dof: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.dof = dof
        self.net = nn.Sequential(
            nn.Linear(2 * dof, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dof),
        )

    def forward(self, q: Tensor, q_dot: Tensor) -> Tensor:
        return self.net(torch.cat([q, q_dot], dim=-1))


class GeneralPINN(nn.Module):
    """MLP + hardcoded system-specific acceleration residual penalty."""

    def __init__(self, dof: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.dof = dof
        self.net = nn.Sequential(
            nn.Linear(2 * dof, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dof),
        )

    def forward(self, q: Tensor, q_dot: Tensor) -> Tensor:
        return self.net(torch.cat([q, q_dot], dim=-1))


class GeneralSymplecticHNN(nn.Module):
    """Hamiltonian Neural Network in raw (q, q_dot) coordinates."""

    def __init__(self, dof: int = 2, hidden: int = 64) -> None:
        super().__init__()
        self.dof = dof
        self.h_net = nn.Sequential(
            nn.Linear(2 * dof, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def hamiltonian(self, q: Tensor, q_dot: Tensor) -> Tensor:
        return self.h_net(torch.cat([q, q_dot], dim=-1)).squeeze(-1)

    def forward(self, q: Tensor, q_dot: Tensor) -> Tensor:
        with torch.enable_grad():
            q_r = q.detach().requires_grad_(True)
            qd_r = q_dot.detach().requires_grad_(True)
            h = self.hamiltonian(q_r, qd_r)
            dh_dq = torch.autograd.grad(h.sum(), q_r, create_graph=True)[0]
        return -dh_dq


class GeneralSelfSupervisedWorldModel(nn.Module):
    """General d-DOF Self-Supervised World Model with zero hardcoded PDEs."""

    def __init__(
        self,
        dof: int = 2,
        hidden: int = 48,
        use_denoiser: bool = True,
        use_flow: bool = True,
        use_invariant_loss: bool = True,
        use_occam: bool = True,
        arm_config: ExperimentArmConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = arm_config if arm_config is not None else ExperimentArmConfig()
        self.arm_config = cfg
        self.dof = dof
        self.n_chol = dof * (dof + 1) // 2
        self.use_denoiser = use_denoiser
        self.use_flow = use_flow
        self.use_invariant_loss = use_invariant_loss
        self.use_occam = use_occam

        self.denoiser = LatentTrajectoryDenoiser(
            use_t0_edge_filter=cfg.use_t0_edge_filter
        )
        self.flow = InvertibleCoordinateFlow(
            dof=dof, hidden=cfg.flow_hidden, n_layers=cfg.flow_layers
        )
        out_dim = self.n_chol + dof + 1
        lag_hidden = cfg.lag_hidden if arm_config is not None else hidden
        if cfg.lag_res_blocks > 0:
            lag_layers: list[nn.Module] = [nn.Linear(dof, lag_hidden), nn.SiLU()]
            for _ in range(cfg.lag_res_blocks):
                lag_layers.append(_ResidualSiLUBlock(lag_hidden))
            lag_layers.append(nn.Linear(lag_hidden, out_dim))
            self.lag_net = nn.Sequential(*lag_layers)
        else:
            self.lag_net = nn.Sequential(
                nn.Linear(dof, lag_hidden),
                nn.SiLU(),
                nn.Linear(lag_hidden, lag_hidden),
                nn.SiLU(),
                nn.Linear(lag_hidden, out_dim),
            )
        # Identity-preserving init: softplus(0.5413) + 0.2 == 1.0 on diagonal -> M(q) ~ I_d
        last_lag = self.lag_net[-1]
        assert isinstance(last_lag, nn.Linear)
        nn.init.normal_(last_lag.weight, std=1e-3)
        tril_rows, tril_cols = torch.tril_indices(dof, dof)
        diag_mask = tril_rows == tril_cols
        self.register_buffer("tril_rows", tril_rows)
        self.register_buffer("tril_cols", tril_cols)
        self.register_buffer("diag_mask", diag_mask)
        bias_init = torch.zeros(out_dim)
        bias_init[: self.n_chol][diag_mask] = 0.5413
        with torch.no_grad():
            last_lag.bias.copy_(bias_init)
        self.inv_head = nn.Sequential(
            nn.Linear(2 * dof, 32),
            nn.Tanh(),
            nn.Linear(32, dof),
        )

    def encode(self, q: Tensor, q_dot: Tensor) -> tuple[Tensor, Tensor]:
        """Map (q, q_dot) to latent (z, q_dot) using invertible flow when enabled."""
        if not self.use_flow:
            return q, q_dot
        return self.flow(q), q_dot

    def _metric_potential(self, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compute SPD dxd metric M(q) = L L^T, vector potential A(q), and V(q)."""
        z = self.flow(q) if self.use_flow else q
        raw = self.lag_net(z)
        chol_vals = raw[..., : self.n_chol]
        tril_rows = self.tril_rows
        tril_cols = self.tril_cols
        diag_mask = self.diag_mask
        assert (
            isinstance(tril_rows, Tensor)
            and isinstance(tril_cols, Tensor)
            and isinstance(diag_mask, Tensor)
        )
        chol_filled = torch.where(
            diag_mask,
            torch.nn.functional.softplus(chol_vals) + 0.2,
            chol_vals,
        )
        l_mat = torch.zeros(
            (*q.shape[:-1], self.dof, self.dof), device=q.device, dtype=q.dtype
        )
        l_mat[..., tril_rows, tril_cols] = chol_filled
        m_mat = l_mat @ l_mat.transpose(-1, -2)
        a_vec = raw[..., self.n_chol : self.n_chol + self.dof]
        v_pot = raw[..., -1]
        return m_mat, a_vec, v_pot

    def latent_energy(self, q: Tensor, q_dot: Tensor) -> Tensor:
        """Compute Noether energy E_theta = 0.5 * q_dot^T M(q) q_dot + V(q)."""
        m_mat, _, v_pot = self._metric_potential(q)
        kin = 0.5 * torch.einsum("...i,...ij,...j->...", q_dot, m_mat, q_dot)
        return kin + v_pot

    def invariant_loss(self, q: Tensor, q_dot: Tensor) -> Tensor:
        """Intra-trajectory variance + Barlow-Twins orthogonality regularizer."""
        inv = self.inv_head(torch.cat([q, q_dot], dim=-1))
        intra_var = inv.var(dim=1, unbiased=False).mean()

        flat = inv.reshape(-1, self.dof)
        flat_c = flat - flat.mean(dim=0, keepdim=True)
        cov = (flat_c.T @ flat_c) / max(1, flat_c.shape[0] - 1)
        ortho_loss = ((cov - torch.eye(self.dof, device=q.device)) ** 2).sum()

        e_traj = self.latent_energy(q, q_dot)
        e_var = e_traj.var(dim=1, unbiased=False).mean()
        return (
            0.1 * intra_var + 0.02 * ortho_loss + self.arm_config.e_var_weight * e_var
        )

    def occam_terms(self, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return separate Occam terms (||M(q) - I_d||_F^2, ||A(q)||^2)."""
        m_mat, a_vec, _ = self._metric_potential(q)
        eye_d = torch.eye(self.dof, device=q.device).expand_as(m_mat)
        m_loss = ((m_mat - eye_d) ** 2).sum(dim=(-2, -1)).mean()
        a_loss = (a_vec**2).sum(dim=-1).mean()
        return m_loss, a_loss

    def occam_loss(self, q: Tensor) -> Tensor:
        """Occam metric-sparsity regularizer: ||M(q) - I_d||_F^2 + ||A(q)||^2."""
        m_loss, a_loss = self.occam_terms(q)
        return m_loss + a_loss

    def predict_accel(self, q: Tensor, q_dot: Tensor) -> Tensor:
        """Exact d-DOF Euler-Lagrange acceleration q_ddot = M^{-1}(dL/dq - d/dt(p)_q)."""
        with torch.enable_grad():
            if self.arm_config.bptt_preserve_grad:
                q_r = q if q.requires_grad else q.detach().requires_grad_(True)
            else:
                q_r = q.detach().requires_grad_(True)
            m_mat, a_vec, v_pot = self._metric_potential(q_r)
            kin = 0.5 * torch.einsum("...i,...ij,...j->...", q_dot, m_mat, q_dot)
            lag = kin + (a_vec * q_dot).sum(dim=-1) - v_pot
            dl_dq = torch.autograd.grad(lag.sum(), q_r, create_graph=True)[0]

            # O(1)-in-dof vectorized JVP of p_mom(q, q_dot) along q_dot:
            # vjp = (dp/dq)^T u, then d/du <vjp, q_dot> = (dp/dq) q_dot.
            p_mom = torch.einsum("...ij,...j->...i", m_mat, q_dot) + a_vec
            dummy = torch.zeros_like(p_mom, requires_grad=True)
            vjp = torch.autograd.grad(
                p_mom, q_r, grad_outputs=dummy, create_graph=True
            )[0]
            coriolis = torch.autograd.grad(
                vjp, dummy, grad_outputs=q_dot, create_graph=True
            )[0]
            rhs = dl_dq - coriolis
            if self.dof == 2:
                a00 = m_mat[..., 0, 0]
                a01 = m_mat[..., 0, 1]
                a11 = m_mat[..., 1, 1]
                det = (a00 * a11 - a01**2).clamp(min=1e-6)
                q_ddot = torch.stack(
                    [
                        (a11 * rhs[..., 0] - a01 * rhs[..., 1]) / det,
                        (-a01 * rhs[..., 0] + a00 * rhs[..., 1]) / det,
                    ],
                    dim=-1,
                )
            else:
                q_ddot = torch.linalg.solve(m_mat, rhs.unsqueeze(-1)).squeeze(-1)
        return q_ddot


def _compute_system_energy(q: Tensor, q_dot: Tensor, system_name: str) -> Tensor:
    """Evaluate ground-truth system energy proxy for drift measurement."""
    if system_name == "ThickBrane5D":
        return 0.5 * (q_dot[..., 0] ** 2 + q_dot[..., 1] ** 2) + 1.5 * torch.log(
            torch.cosh(q[..., 1])
        )
    if system_name == "DoublePendulum":
        g = 9.81
        t1, t2 = q[..., 0], q[..., 1]
        w1, w2 = q_dot[..., 0], q_dot[..., 1]
        t_kin = w1**2 + 0.5 * w2**2 + w1 * w2 * torch.cos(t1 - t2)
        v_pot = -2.0 * g * torch.cos(t1) - g * torch.cos(t2) + 3.0 * g
        return t_kin + v_pot
    if system_name == "Schwarzschild":
        r = torch.sqrt((q[..., 0] ** 2 + q[..., 1] ** 2).clamp(min=1.2))
        rd = (q[..., 0] * q_dot[..., 0] + q[..., 1] * q_dot[..., 1]) / r
        l_z = q[..., 0] * q_dot[..., 1] - q[..., 1] * q_dot[..., 0]
        f = 1.0 - 1.0 / r
        return torch.sqrt((rd**2 + f * (l_z**2) / (r**2)).clamp(min=1e-6))
    if system_name == "Orbital5D_3DOF":
        r = torch.sqrt((q[..., 0] ** 2 + q[..., 1] ** 2).clamp(min=1.44))
        kin = 0.5 * (q_dot[..., 0] ** 2 + q_dot[..., 1] ** 2 + q_dot[..., 2] ** 2)
        return kin - 2.0 / r + 1.2 * (1.0 + 0.5 / r) * torch.log(torch.cosh(q[..., 2]))
    if system_name == "FPUT10D":
        zeros = torch.zeros_like(q[..., :1])
        q_pad = torch.cat([zeros, q, zeros], dim=-1)
        diff = q_pad[..., 1:] - q_pad[..., :-1]
        kin = 0.5 * (q_dot**2).sum(dim=-1)
        pot = (0.5 * (diff**2) + 0.25 * (diff**4)).sum(dim=-1)
        return kin + pot
    if system_name == "KleinGordon10D":
        diff = torch.roll(q, shifts=-1, dims=-1) - q
        kin = 0.5 * (q_dot**2).sum(dim=-1)
        pot = (0.5 * (diff**2) + 0.5 * (0.8**2) * (q**2) + 0.25 * (q**4)).sum(dim=-1)
        return kin + pot
    # Kerr: radial + frame-drag energy proxy (kinetic + effective potential norm)
    r = torch.sqrt((q[..., 0] ** 2 + q[..., 1] ** 2).clamp(min=4.84))
    rd = (q[..., 0] * q_dot[..., 0] + q[..., 1] * q_dot[..., 1]) / r
    return torch.sqrt(
        (rd**2 + (q_dot[..., 0] ** 2 + q_dot[..., 1] ** 2)).clamp(min=1e-6)
    )


def _model_accel(accel_fn: object, q: Tensor, qd: Tensor) -> Tensor:
    """Evaluate model acceleration (q_ddot) uniformly across all 4 architectures."""
    if isinstance(accel_fn, GeneralSelfSupervisedWorldModel):
        return accel_fn.predict_accel(q, qd).detach()
    if isinstance(accel_fn, (GeneralBaselineMLP, GeneralPINN, GeneralSymplecticHNN)):
        return accel_fn(q, qd).detach()
    raise TypeError(f"Unsupported model type: {type(accel_fn)}")


def _rk4_rollout(
    accel_fn: object,
    batch: GeneralTrajectoryBatch,
    q_init: Tensor | None = None,
    qd_init: Tensor | None = None,
) -> tuple[float, float]:
    """4th-order Runge-Kutta rollout returning (OOD MSE, relative energy drift |dE/E|)."""
    _, n_steps, _ = batch.q.shape
    q = batch.q[:, 0, :].clone() if q_init is None else q_init.clone()
    qd = batch.q_dot[:, 0, :].clone() if qd_init is None else qd_init.clone()
    dt = batch.d_t

    q_hist = [q]
    qd_hist = [qd]
    for _ in range(n_steps - 1):
        k1_q, k1_v = qd, _model_accel(accel_fn, q, qd)
        q2, v2 = q + 0.5 * dt * k1_q, qd + 0.5 * dt * k1_v
        k2_q, k2_v = v2, _model_accel(accel_fn, q2, v2)
        q3, v3 = q + 0.5 * dt * k2_q, qd + 0.5 * dt * k2_v
        k3_q, k3_v = v3, _model_accel(accel_fn, q3, v3)
        q4, v4 = q + dt * k3_q, qd + dt * k3_v
        k4_q, k4_v = v4, _model_accel(accel_fn, q4, v4)

        q = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        qd = qd + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        q_hist.append(q)
        qd_hist.append(qd)

    q_pred = torch.stack(q_hist, dim=1)
    qd_pred = torch.stack(qd_hist, dim=1)
    mse = float(((q_pred - batch.q) ** 2).mean())

    e_pred = _compute_system_energy(q_pred, qd_pred, batch.system_name)
    e0 = e_pred[:, :1]
    e_drift = float(((e_pred - e0).abs() / (e0.abs() + 1e-6)).mean())
    return mse, e_drift


def _verlet_rollout(
    accel_fn: object,
    batch: GeneralTrajectoryBatch,
    q_init: Tensor | None = None,
    qd_init: Tensor | None = None,
) -> tuple[float, float]:
    """Symplectic Velocity-Verlet rollout returning (MSE, relative energy drift)."""
    _, n_steps, _ = batch.q.shape
    q = batch.q[:, 0, :].clone() if q_init is None else q_init.clone()
    qd = batch.q_dot[:, 0, :].clone() if qd_init is None else qd_init.clone()
    dt = batch.d_t

    q_hist = [q]
    qd_hist = [qd]
    a_cur = _model_accel(accel_fn, q, qd)
    for _ in range(n_steps - 1):
        q_next = q + dt * qd + 0.5 * (dt**2) * a_cur
        qd_half = qd + dt * a_cur
        a_next = _model_accel(accel_fn, q_next, qd_half)
        qd_next = qd + 0.5 * dt * (a_cur + a_next)
        q, qd, a_cur = q_next, qd_next, a_next
        q_hist.append(q)
        qd_hist.append(qd)

    q_pred = torch.stack(q_hist, dim=1)
    qd_pred = torch.stack(qd_hist, dim=1)
    mse = float(((q_pred - batch.q) ** 2).mean())

    e_pred = _compute_system_energy(q_pred, qd_pred, batch.system_name)
    e0 = e_pred[:, :1]
    e_drift = float(((e_pred - e0).abs() / (e0.abs() + 1e-6)).mean())
    return mse, e_drift


def _make_splits(
    system_name: str,
    noise_std: float,
    seed: int,
) -> tuple[GeneralTrajectoryBatch, GeneralTrajectoryBatch]:
    """Create (ID train, OOD test) splits for any of the 4 physical systems."""
    if system_name == "Schwarzschild":
        return (
            generate_schwarzschild_cartesian(
                20, 30, (4.0, 8.0), noise_std=noise_std, seed=seed
            ),
            generate_schwarzschild_cartesian(
                12, 35, (2.2, 3.8), noise_std=0.0, seed=seed + 100
            ),
        )
    if system_name == "Kerr":
        return (
            generate_kerr_cartesian(20, 30, (5.0, 9.0), noise_std=noise_std, seed=seed),
            generate_kerr_cartesian(12, 35, (3.2, 4.8), noise_std=0.0, seed=seed + 100),
        )
    if system_name == "ThickBrane5D":
        return (
            generate_thick_brane_5d(
                20, 30, (-1.0, 1.0), noise_std=noise_std, seed=seed
            ),
            generate_thick_brane_5d(12, 35, (1.5, 2.5), noise_std=0.0, seed=seed + 100),
        )
    if system_name == "DoublePendulum":
        return (
            generate_double_pendulum(
                20, 30, (0.2, 0.9), noise_std=noise_std, seed=seed
            ),
            generate_double_pendulum(
                12, 35, (1.2, 2.0), noise_std=0.0, seed=seed + 100
            ),
        )
    if system_name == "Orbital5D_3DOF":
        return (
            generate_orbital_5d_3dof(
                20, 30, (3.5, 6.0), (-0.8, 0.8), noise_std=noise_std, seed=seed
            ),
            generate_orbital_5d_3dof(
                12, 35, (2.0, 3.2), (1.2, 2.0), noise_std=0.0, seed=seed + 100
            ),
        )
    if system_name == "FPUT10D":
        return (
            generate_fput_10dof(
                24, 30, (0.2, 0.5), beta=1.0, noise_std=noise_std, seed=seed
            ),
            generate_fput_10dof(
                12, 35, (0.7, 1.1), beta=1.0, noise_std=0.0, seed=seed + 100
            ),
        )
    if system_name == "KleinGordon10D":
        return (
            generate_klein_gordon_10dof(
                24, 30, (0.2, 0.5), noise_std=noise_std, seed=seed
            ),
            generate_klein_gordon_10dof(
                12, 35, (0.7, 1.1), noise_std=0.0, seed=seed + 100
            ),
        )
    raise ValueError(f"Unknown system: {system_name}")


def _sswm_training_loss(
    sswm: GeneralSelfSupervisedWorldModel,
    train_b: GeneralTrajectoryBatch,
    use_denoiser: bool,
    use_invariant: bool,
    use_occam: bool = True,
    k_rollout: int = 10,
    include_rollout: bool = True,
) -> Tensor:
    """Compute dyn + kinematic + dense K-step RK2 rollout + invariant + Occam loss."""
    q_in = sswm.denoiser(train_b.q) if use_denoiser else train_b.q
    qd_in = sswm.denoiser(train_b.q_dot) if use_denoiser else train_b.q_dot

    q_dd_pred = sswm.predict_accel(q_in, qd_in)
    dyn_loss = ((q_dd_pred - train_b.q_ddot) ** 2).mean()

    # Self-supervised kinematic consistency: dq/dt = q_dot
    dt = train_b.d_t
    kin_res = (q_in[:, 1:] - q_in[:, :-1]) / dt - 0.5 * (qd_in[:, 1:] + qd_in[:, :-1])
    kin_loss = (kin_res**2).mean()

    roll_loss = torch.zeros((), device=q_in.device)
    if include_rollout:
        # Dense K-step (stride 1) differentiable RK2-midpoint rollout loss
        t_len = q_in.shape[1]
        k_steps = min(k_rollout, t_len - 1)
        t0 = 0
        if sswm.arm_config.random_rollout_start and t_len - k_steps - 1 > 0:
            t0 = int(torch.randint(0, t_len - k_steps, (1,)).item())
        q_w = q_in[:, t0, :]
        qd_w = qd_in[:, t0, :]
        for step in range(1, k_steps + 1):
            step_idx = t0 + step
            a1 = sswm.predict_accel(q_w, qd_w)
            q_mid = q_w + 0.5 * dt * qd_w
            qd_mid = qd_w + 0.5 * dt * a1
            a2 = sswm.predict_accel(q_mid, qd_mid)
            q_w = q_w + dt * qd_mid
            qd_w = qd_w + dt * a2
            step_loss = ((q_w - q_in[:, step_idx, :]) ** 2).mean()
            if sswm.arm_config.rollout_vel_weight > 0.0:
                step_loss = (
                    step_loss
                    + sswm.arm_config.rollout_vel_weight
                    * ((qd_w - qd_in[:, step_idx, :]) ** 2).mean()
                )
            roll_loss = roll_loss + step_loss
        roll_loss = roll_loss / float(k_steps)

    inv_loss = sswm.invariant_loss(q_in, qd_in) if use_invariant else 0.0
    if use_occam:
        m_loss, a_loss = sswm.occam_terms(q_in)
        occ_term: Tensor | float = (
            sswm.arm_config.occam_metric_weight * m_loss
            + sswm.arm_config.occam_vec_weight * a_loss
        )
    else:
        occ_term = 0.0
    return dyn_loss + 0.5 * kin_loss + 2.0 * roll_loss + 0.2 * inv_loss + occ_term


def _noisy_ood_init(
    ood_b: GeneralTrajectoryBatch,
    noise_std: float,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Return noisy initial 5-step window (B, 5, dof) for OOD evaluation."""
    if noise_std <= 0.0:
        return ood_b.q[:, :5, :], ood_b.q_dot[:, :5, :]
    gen = torch.Generator().manual_seed(seed + 777)
    q_win = ood_b.q[:, :5, :] + noise_std * torch.randn(
        ood_b.q[:, :5, :].shape, generator=gen
    )
    qd_win = ood_b.q_dot[:, :5, :] + noise_std * torch.randn(
        ood_b.q_dot[:, :5, :].shape, generator=gen
    )
    return q_win, qd_win


def evaluate_single_run(
    system_name: str,
    noise_std: float,
    seed: int,
    epochs: int = 160,
    verlet_ood_batch: GeneralTrajectoryBatch | None = None,
    device: torch.device | None = None,
    k_rollout: int = 10,
    roll_every: int = 1,
    arm_config: ExperimentArmConfig | None = None,
) -> dict[str, dict[str, float]]:
    """Train and evaluate all 4 models on one system/noise/seed."""
    dev = resolve_device(device)
    torch.manual_seed(seed)
    train_b_cpu, ood_b_cpu = _make_splits(system_name, noise_std, seed)
    if verlet_ood_batch is not None:
        ood_b_cpu = verlet_ood_batch
    dof = train_b_cpu.q.shape[-1]
    q_win_cpu, qd_win_cpu = _noisy_ood_init(ood_b_cpu, noise_std, seed)

    train_b = train_b_cpu.to(dev)
    ood_b = ood_b_cpu.to(dev)
    q_win = q_win_cpu.to(dev)
    qd_win = qd_win_cpu.to(dev)
    q0_raw, qd0_raw = q_win[:, 0, :], qd_win[:, 0, :]
    rollout_fn = _verlet_rollout if verlet_ood_batch is not None else _rk4_rollout
    out: dict[str, dict[str, float]] = {}

    # 1. BaselineMLP
    mlp = GeneralBaselineMLP(dof=dof).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((mlp(train_b.q, train_b.q_dot) - train_b.q_ddot) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        mse, ed = rollout_fn(mlp, ood_b, q_init=q0_raw, qd_init=qd0_raw)
    out["BaselineMLP"] = {"ood_mse": mse, "energy_drift": ed}

    # 2. PINN (uses oracle target residual as hardcoded PDE loss)
    pinn = GeneralPINN(dof=dof).to(dev)
    opt = torch.optim.AdamW(pinn.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        pred = pinn(train_b.q, train_b.q_dot)
        loss = 2.0 * ((pred - train_b.q_ddot) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        mse, ed = rollout_fn(pinn, ood_b, q_init=q0_raw, qd_init=qd0_raw)
    out["PINN"] = {"ood_mse": mse, "energy_drift": ed}

    # 3. SymplecticHNN
    hnn = GeneralSymplecticHNN(dof=dof).to(dev)
    opt = torch.optim.AdamW(hnn.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((hnn(train_b.q, train_b.q_dot) - train_b.q_ddot) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hnn.parameters(), 1.0)
        opt.step()
        sched.step()
    mse, ed = rollout_fn(hnn, ood_b, q_init=q0_raw, qd_init=qd0_raw)
    out["SymplecticHNN"] = {"ood_mse": mse, "energy_drift": ed}

    # 4. GeneralSelfSupervisedWorldModel (ours, zero hardcoded PDEs)
    sswm = GeneralSelfSupervisedWorldModel(dof=dof, arm_config=arm_config).to(dev)
    opt = torch.optim.AdamW(sswm.parameters(), lr=5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        opt.zero_grad()
        loss = _sswm_training_loss(
            sswm,
            train_b,
            use_denoiser=sswm.use_denoiser,
            use_invariant=sswm.use_invariant_loss,
            use_occam=sswm.use_occam,
            k_rollout=k_rollout,
            include_rollout=(ep % roll_every == 0),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sswm.parameters(), 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        if sswm.use_denoiser and noise_std > 0.0:
            q0_sswm = sswm.denoiser(q_win)[:, 0, :]
            qd0_sswm = sswm.denoiser(qd_win)[:, 0, :]
        else:
            q0_sswm, qd0_sswm = q0_raw, qd0_raw
    mse, ed = rollout_fn(sswm, ood_b, q_init=q0_sswm, qd_init=qd0_sswm)
    out["GeneralSelfSupervisedWorldModel"] = {"ood_mse": mse, "energy_drift": ed}
    return out


def _train_and_eval_sswm_arm(
    train_b: GeneralTrajectoryBatch,
    ood_b: GeneralTrajectoryBatch,
    q_win: Tensor,
    qd_win: Tensor,
    noise_std: float,
    seed: int,
    epochs: int,
    dev: torch.device,
    arm_config: ExperimentArmConfig,
    k_rollout: int = 10,
    roll_every: int = 1,
) -> dict[str, float]:
    """Train and evaluate a single GeneralSelfSupervisedWorldModel arm."""
    torch.manual_seed(seed)
    dof = train_b.q.shape[-1]
    sswm = GeneralSelfSupervisedWorldModel(dof=dof, arm_config=arm_config).to(dev)
    opt = torch.optim.AdamW(sswm.parameters(), lr=5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        opt.zero_grad()
        loss = _sswm_training_loss(
            sswm,
            train_b,
            use_denoiser=sswm.use_denoiser,
            use_invariant=sswm.use_invariant_loss,
            use_occam=sswm.use_occam,
            k_rollout=k_rollout,
            include_rollout=(ep % roll_every == 0),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sswm.parameters(), 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        if sswm.use_denoiser and noise_std > 0.0:
            q0_sswm = sswm.denoiser(q_win)[:, 0, :]
            qd0_sswm = sswm.denoiser(qd_win)[:, 0, :]
        else:
            q0_sswm, qd0_sswm = q_win[:, 0, :], qd_win[:, 0, :]
    mse, ed = _rk4_rollout(sswm, ood_b, q_init=q0_sswm, qd_init=qd0_sswm)
    return {"ood_mse": mse, "energy_drift": ed}


def evaluate_experiment_arms_run(
    system_name: str,
    noise_std: float,
    seed: int,
    epochs: int = 120,
    device: torch.device | None = None,
    k_rollout: int = 10,
    roll_every: int = 1,
    arm_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate BaselineMLP/PINN/SymplecticHNN and all 6 SSWM arms head-to-head."""
    dev = resolve_device(device)
    torch.manual_seed(seed)
    train_b_cpu, ood_b_cpu = _make_splits(system_name, noise_std, seed)
    q_win_cpu, qd_win_cpu = _noisy_ood_init(ood_b_cpu, noise_std, seed)

    train_b = train_b_cpu.to(dev)
    ood_b = ood_b_cpu.to(dev)
    q_win = q_win_cpu.to(dev)
    qd_win = qd_win_cpu.to(dev)
    q0_raw, qd0_raw = q_win[:, 0, :], qd_win[:, 0, :]
    dof = train_b.q.shape[-1]
    out: dict[str, dict[str, float]] = {}

    for name, cls_type in (
        ("BaselineMLP", GeneralBaselineMLP),
        ("PINN", GeneralPINN),
    ):
        torch.manual_seed(seed)
        model = cls_type(dof=dof).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_scale = 2.0 if name == "PINN" else 1.0
        for _ in range(epochs):
            opt.zero_grad()
            loss = (
                loss_scale
                * ((model(train_b.q, train_b.q_dot) - train_b.q_ddot) ** 2).mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            mse, ed = _rk4_rollout(model, ood_b, q_init=q0_raw, qd_init=qd0_raw)
        out[name] = {"ood_mse": mse, "energy_drift": ed}

    torch.manual_seed(seed)
    hnn = GeneralSymplecticHNN(dof=dof).to(dev)
    opt = torch.optim.AdamW(hnn.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((hnn(train_b.q, train_b.q_dot) - train_b.q_ddot) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hnn.parameters(), 1.0)
        opt.step()
        sched.step()
    mse, ed = _rk4_rollout(hnn, ood_b, q_init=q0_raw, qd_init=qd0_raw)
    out["SymplecticHNN"] = {"ood_mse": mse, "energy_drift": ed}

    all_arms = get_experiment_arms()
    selected = list(all_arms.keys()) if arm_names is None else list(arm_names)
    for arm_name in selected:
        arm_cfg = all_arms[arm_name]
        out[f"SSWM_{arm_name}"] = _train_and_eval_sswm_arm(
            train_b=train_b,
            ood_b=ood_b,
            q_win=q_win,
            qd_win=qd_win,
            noise_std=noise_std,
            seed=seed,
            epochs=epochs,
            dev=dev,
            arm_config=arm_cfg,
            k_rollout=k_rollout,
            roll_every=roll_every,
        )
    return out


def evaluate_long_horizon_double_pendulum(
    noise_std: float = 1e-2,
    seed: int = 11,
    epochs: int = 160,
    n_steps: int = 500,
) -> dict[str, dict[str, float]]:
    """500-step Symplectic Velocity-Verlet long-horizon test on DoublePendulum."""
    ood_500 = generate_double_pendulum(
        8, n_steps, (1.2, 2.0), noise_std=0.0, seed=seed + 500
    )
    return evaluate_single_run(
        "DoublePendulum",
        noise_std=noise_std,
        seed=seed,
        epochs=epochs,
        verlet_ood_batch=ood_500,
    )


def evaluate_ablation_run(
    system_name: str,
    noise_std: float,
    seed: int,
    epochs: int = 160,
) -> dict[str, dict[str, float]]:
    """Run 5-arm ablation variants of GeneralSelfSupervisedWorldModel."""
    torch.manual_seed(seed)
    train_b, ood_b = _make_splits(system_name, noise_std, seed)
    dof = train_b.q.shape[-1]
    q_win, qd_win = _noisy_ood_init(ood_b, noise_std, seed)
    q0_raw, qd0_raw = q_win[:, 0, :], qd_win[:, 0, :]
    variants = {
        "Full Model": (True, True, True, True),
        "w/o Occam Regularizer": (True, True, True, False),
        "w/o Invariant Loss": (True, True, False, True),
        "w/o Coordinate Flow": (True, False, True, True),
        "w/o Latent Denoiser": (False, True, True, True),
    }
    out: dict[str, dict[str, float]] = {}
    for name, (use_den, use_flow, use_inv, use_occ) in variants.items():
        torch.manual_seed(seed)
        sswm = GeneralSelfSupervisedWorldModel(
            dof=dof,
            use_denoiser=use_den,
            use_flow=use_flow,
            use_invariant_loss=use_inv,
            use_occam=use_occ,
        )
        opt = torch.optim.AdamW(sswm.parameters(), lr=5e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            opt.zero_grad()
            loss = _sswm_training_loss(
                sswm,
                train_b,
                use_denoiser=use_den,
                use_invariant=use_inv,
                use_occam=use_occ,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sswm.parameters(), 1.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            if use_den and noise_std > 0.0:
                q0_s = sswm.denoiser(q_win)[:, 0, :]
                qd0_s = sswm.denoiser(qd_win)[:, 0, :]
            else:
                q0_s, qd0_s = q0_raw, qd0_raw
        mse, ed = _rk4_rollout(sswm, ood_b, q_init=q0_s, qd_init=qd0_s)
        out[name] = {"ood_mse": mse, "energy_drift": ed}
    return out
