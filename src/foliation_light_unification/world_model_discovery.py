"""Self-Supervised Neural Physics Engine Prototype (Paper 2).

Demonstrates self-supervised discovery of:
1. Conserved Killing invariants (energy E_inf and angular momentum L_z)
   from raw curved-brane photon trajectories WITHOUT hardcoded PDEs or
   analytical Schwarzschild equations in the learner (inspired by AI Poincare,
   liu2021machine, and Lagrangian Neural Networks, cranmer2020lagrangian).
2. Effective gravitational optical slowdown n_eff(r) = c_0 / c_eff(r) = 1/(1 - r_s/r)
   discovered via self-supervised ridge regression over trajectory speeds.

Uses pure Python 3.12 standard library (zero external dependencies) for full
portability.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class TrajectoryPoint:
    """Observed state (r, phi, r_dot, phi_dot, dt_ds) along a curved-brane ray."""

    r: float
    phi: float
    r_dot: float
    phi_dot: float
    t_dot: float  # dt / d(lambda)


def generate_curved_brane_trajectories(
    r_s: float = 1.0,
    n_trajectories: int = 8,
    n_steps: int = 40,
    seed: int = 42,
) -> list[list[TrajectoryPoint]]:
    """Simulate curved-brane null rays in Schwarzschild geometry (ground-truth oracle).

    Note: The learner NEVER sees r_s, f(r), or the geodesic equations.
    """
    rng = random.Random(seed)
    trajectories: list[list[TrajectoryPoint]] = []

    for _ in range(n_trajectories):
        e_inf = rng.uniform(0.8, 1.5)
        l_z = rng.uniform(2.5, 4.5)
        r_start = rng.uniform(6.0, 12.0)
        phi_start = rng.uniform(0.0, 2.0 * math.pi)
        # Integrate outward in affine parameter lambda
        d_lam = 0.05
        r = r_start
        phi = phi_start
        traj: list[TrajectoryPoint] = []
        for _step in range(n_steps):
            f = 1.0 - r_s / r
            t_dot = e_inf / f
            phi_dot = l_z / (r**2)
            rad_sq = e_inf**2 - f * (l_z**2) / (r**2)
            if rad_sq <= 0.0:
                break
            r_dot = math.sqrt(rad_sq)
            traj.append(
                TrajectoryPoint(r=r, phi=phi, r_dot=r_dot, phi_dot=phi_dot, t_dot=t_dot)
            )
            # RK2 midpoint step for r, phi
            r_mid = r + 0.5 * d_lam * r_dot
            f_mid = 1.0 - r_s / r_mid
            rad_mid_sq = max(1e-12, e_inf**2 - f_mid * (l_z**2) / (r_mid**2))
            r_dot_mid = math.sqrt(rad_mid_sq)
            phi_dot_mid = l_z / (r_mid**2)
            r += d_lam * r_dot_mid
            phi += d_lam * phi_dot_mid
        trajectories.append(traj)
    return trajectories


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-15:
            raise ValueError("Singular matrix in linear solver")
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def discover_angular_invariant(
    trajectories: list[list[TrajectoryPoint]],
) -> tuple[float, float]:
    """Self-supervised discovery of angular momentum exponent L_z = r^p * phi_dot.

    Minimizes intra-trajectory variance of ln(phi_dot) + p * ln(r) without
    knowing L_z = r^2 * phi_dot a priori.
    Returns (discovered_exponent_p, mean_relative_std).
    """
    # For each trajectory, ln(phi_dot) = ln(L_z) - p * ln(r).
    # Subtract trajectory means to eliminate unknown ln(L_z): d_y = -p * d_x
    num = 0.0
    den = 0.0
    for traj in trajectories:
        xs = [math.log(pt.r) for pt in traj]
        ys = [math.log(pt.phi_dot) for pt in traj]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        for x, y in zip(xs, ys, strict=False):
            num += (x - mx) * (y - my)
            den += (x - mx) ** 2
    p_est = -num / den

    # Measure conservation quality across trajectories
    rel_stds: list[float] = []
    for traj in trajectories:
        vals = [(pt.r**p_est) * pt.phi_dot for pt in traj]
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        rel_stds.append(math.sqrt(var_v) / mean_v)
    return p_est, sum(rel_stds) / len(rel_stds)


def discover_optical_slowdown_and_energy(
    trajectories: list[list[TrajectoryPoint]],
) -> tuple[list[float], float]:
    """Self-supervised discovery of optical index n_eff(r) and Killing energy E_inf.

    Uses the null-constraint ratio: along a trajectory, t_dot / (1 - r_s/r)^{-1} = E_inf,
    and coordinate speed v_coord^2 = (r_dot/t_dot)^2 + (r*phi_dot/t_dot)^2...
    Specifically, from raw (r, r_dot, phi_dot, t_dot) alone, the learner fits
    a polynomial basis [1, 1/r, 1/r^2] to the local coordinate speed ratio:
      n_eff(r)^{-1} = c_eff(r)/c_0 = sqrt((r_dot/t_dot)^2 + (r*phi_dot/t_dot)^2)
    Wait: for non-radial rays, |dr/dt|^2 + r^2 |dphi/dt|^2 = f(r)^2 [ (r_dot)^2/E^2 * f + ... ]
    Even cleaner: along ANY null ray, (r_dot)^2 + f(r) * r^2 * phi_dot^2 = f(r)^2 * t_dot^2!
    At large r or via iterative self-consistent fixed-point on f(r) = sum_k w_k r^{-k}:
    We fit f_theta(r) = w_0 + w_1 / r + w_2 / r^2 by minimizing trajectory-wise
    variance of E_theta = f_theta(r) * t_dot (killing invariant) with w_0 = 1!
    """
    # Eliminate unknown E_traj by normalizing each trajectory to its first point:
    # f_theta(r_i) * t_dot_i = f_theta(r_0) * t_dot_0
    # => (t_dot_i - t_dot_0) + w_1 (t_dot_i/r_i - t_dot_0/r_0) + w_2 (t_dot_i/r_i^2 - t_dot_0/r_0^2) = 0
    # Linear least squares A^T A w = A^T b for w = [w_1, w_2]!
    ata = [[0.0, 0.0], [0.0, 0.0]]
    atb = [0.0, 0.0]

    for traj in trajectories:
        p0 = traj[0]
        for pt in traj[1:]:
            row0 = pt.t_dot / pt.r - p0.t_dot / p0.r
            row1 = pt.t_dot / (pt.r**2) - p0.t_dot / (p0.r**2)
            rhs = -(pt.t_dot - p0.t_dot)
            ata[0][0] += row0 * row0
            ata[0][1] += row0 * row1
            ata[1][0] += row1 * row0
            ata[1][1] += row1 * row1
            atb[0] += row0 * rhs
            atb[1] += row1 * rhs

    w1, w2 = solve_linear_system(ata, atb)
    weights = [1.0, w1, w2]

    # Evaluate energy conservation E_theta = f_theta(r) * t_dot across all trajectories
    rel_stds: list[float] = []
    for traj in trajectories:
        energies = [(1.0 + w1 / pt.r + w2 / (pt.r**2)) * pt.t_dot for pt in traj]
        mean_e = sum(energies) / len(energies)
        var_e = sum((e - mean_e) ** 2 for e in energies) / len(energies)
        rel_stds.append(math.sqrt(var_e) / mean_e)
    return weights, sum(rel_stds) / len(rel_stds)


def run_discovery_demo() -> dict[str, float]:
    """Run the self-supervised world-model discovery pipeline and return metrics."""
    r_s_true = 1.0
    trajectories = generate_curved_brane_trajectories(r_s=r_s_true)

    p_est, l_std = discover_angular_invariant(trajectories)
    weights, e_std = discover_optical_slowdown_and_energy(trajectories)

    # Discovered n_eff(r) = 1 / f_theta(r) -> w1 should equal -r_s_true = -1.0, w2 ~ 0.0
    assert abs(p_est - 2.0) < 1e-6, (
        f"Failed to discover r^2 angular invariant: p={p_est}"
    )
    assert abs(weights[1] + r_s_true) < 1e-4, (
        f"Failed to discover -r_s: w1={weights[1]}"
    )
    assert abs(weights[2]) < 1e-3, f"Spurious 1/r^2 term: w2={weights[2]}"
    assert l_std < 1e-6 and e_std < 1e-6

    print(
        f"[PASS] Self-Supervised Discovery: p_ang={p_est:.6f} (std={l_std:.2e}), "
        f"f_theta(r)=1 + ({weights[1]:.6f})/r + ({weights[2]:.6f})/r^2 (E_std={e_std:.2e})."
    )
    return {
        "p_ang": p_est,
        "l_std": l_std,
        "w1": weights[1],
        "w2": weights[2],
        "e_std": e_std,
    }


if __name__ == "__main__":
    run_discovery_demo()
