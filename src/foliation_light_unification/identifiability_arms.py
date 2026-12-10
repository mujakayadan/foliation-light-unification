"""Empirical identifiability study across coordinate and gauge charts.

Evaluates the unmodified ``world_model_discovery`` learner across five paired
coordinate/gauge arms over multiple seeds:
- ``areal_r``: Schwarzschild areal coordinate ``r``
- ``isotropic``: isotropic radial coordinate ``r = r_bar * (1 + r_s / (4 * r_bar))^2``
- ``gullstrand_painleve``: Gullstrand-Painleve time-radial mixed chart
- ``smooth_diffeo``: smooth nonlinear radial diffeomorphism ``r_tilde = r + a * r^2``
- ``global_scale``: unknown global scale ``(r, t) -> (c * r, c * t)``

All conclusions are empirical (status ``derived``), not formal proofs.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from foliation_light_unification.world_model_discovery import (
    TrajectoryPoint,
    discover_angular_invariant,
    discover_optical_slowdown_and_energy,
    generate_curved_brane_trajectories,
)

DEFAULT_SEEDS: tuple[int, ...] = (11, 22, 33, 44, 55)
DEFAULT_R_S: float = 1.0
DEFAULT_DIFFEO_A: float = 0.02
DEFAULT_SCALE_C: float = 3.5

ARM_NAMES: tuple[str, ...] = (
    "areal_r",
    "isotropic",
    "gullstrand_painleve",
    "smooth_diffeo",
    "global_scale",
)


@dataclass(frozen=True)
class ChartSpec:
    """Coordinate/gauge chart specification for empirical identifiability tests."""

    name: str
    description: str
    preserves_areal_r: bool
    preserves_killing_time: bool
    areal_to_chart_r: Callable[[float, float], float]
    chart_to_areal_r: Callable[[float, float], float]
    transform_point: Callable[[TrajectoryPoint, float], TrajectoryPoint]
    covariant_energy: Callable[[TrajectoryPoint, float], float]


def build_chart_specs(
    *,
    diffeo_a: float = DEFAULT_DIFFEO_A,
    scale_c: float = DEFAULT_SCALE_C,
) -> dict[str, ChartSpec]:
    """Construct the five coordinate/gauge chart transformations."""
    if diffeo_a <= 0.0:
        raise ValueError(f"diffeo_a must be positive, got {diffeo_a}")
    if scale_c <= 0.0:
        raise ValueError(f"scale_c must be positive, got {scale_c}")

    def areal_r_id(r: float, _r_s: float) -> float:
        return r

    def areal_transform(pt: TrajectoryPoint, _r_s: float) -> TrajectoryPoint:
        return pt

    def areal_energy(pt: TrajectoryPoint, r_s: float) -> float:
        return (1.0 - r_s / pt.r) * pt.t_dot

    def iso_from_areal(r: float, r_s: float) -> float:
        if r <= r_s:
            raise ValueError(f"Isotropic chart requires r > r_s ({r_s}), got r={r}")
        return 0.5 * (r - 0.5 * r_s + math.sqrt(r * (r - r_s)))

    def iso_to_areal(r_bar: float, r_s: float) -> float:
        if r_bar <= 0.25 * r_s:
            raise ValueError(
                f"Isotropic inverse requires r_bar > r_s/4 ({0.25 * r_s}), got {r_bar}"
            )
        return r_bar * (1.0 + r_s / (4.0 * r_bar)) ** 2

    def iso_transform(pt: TrajectoryPoint, r_s: float) -> TrajectoryPoint:
        r_bar = iso_from_areal(pt.r, r_s)
        dr_drbar = 1.0 - (r_s**2) / (16.0 * (r_bar**2))
        return TrajectoryPoint(
            r=r_bar,
            phi=pt.phi,
            r_dot=pt.r_dot / dr_drbar,
            phi_dot=pt.phi_dot,
            t_dot=pt.t_dot,
        )

    def iso_energy(pt: TrajectoryPoint, r_s: float) -> float:
        r_areal = iso_to_areal(pt.r, r_s)
        return (1.0 - r_s / r_areal) * pt.t_dot

    def gp_transform(pt: TrajectoryPoint, r_s: float) -> TrajectoryPoint:
        if pt.r <= r_s:
            raise ValueError(f"GP chart requires r > r_s ({r_s}), got r={pt.r}")
        f = 1.0 - r_s / pt.r
        t_gp_dot = pt.t_dot + (math.sqrt(r_s / pt.r) / f) * pt.r_dot
        return TrajectoryPoint(
            r=pt.r,
            phi=pt.phi,
            r_dot=pt.r_dot,
            phi_dot=pt.phi_dot,
            t_dot=t_gp_dot,
        )

    def gp_energy(pt: TrajectoryPoint, r_s: float) -> float:
        f = 1.0 - r_s / pt.r
        return f * pt.t_dot - math.sqrt(r_s / pt.r) * pt.r_dot

    def diffeo_from_areal(r: float, _r_s: float) -> float:
        return r + diffeo_a * (r**2)

    def diffeo_to_areal(r_tilde: float, _r_s: float) -> float:
        if r_tilde <= 0.0:
            raise ValueError(f"Diffeo inverse requires r_tilde > 0, got {r_tilde}")
        return (-1.0 + math.sqrt(1.0 + 4.0 * diffeo_a * r_tilde)) / (2.0 * diffeo_a)

    def diffeo_transform(pt: TrajectoryPoint, _r_s: float) -> TrajectoryPoint:
        r_tilde = pt.r + diffeo_a * (pt.r**2)
        dr_tilde_dr = 1.0 + 2.0 * diffeo_a * pt.r
        return TrajectoryPoint(
            r=r_tilde,
            phi=pt.phi,
            r_dot=dr_tilde_dr * pt.r_dot,
            phi_dot=pt.phi_dot,
            t_dot=pt.t_dot,
        )

    def diffeo_energy(pt: TrajectoryPoint, r_s: float) -> float:
        r_areal = diffeo_to_areal(pt.r, r_s)
        return (1.0 - r_s / r_areal) * pt.t_dot

    def scale_from_areal(r: float, _r_s: float) -> float:
        return scale_c * r

    def scale_to_areal(r_scaled: float, _r_s: float) -> float:
        return r_scaled / scale_c

    def scale_transform(pt: TrajectoryPoint, _r_s: float) -> TrajectoryPoint:
        return TrajectoryPoint(
            r=scale_c * pt.r,
            phi=pt.phi,
            r_dot=scale_c * pt.r_dot,
            phi_dot=pt.phi_dot,
            t_dot=scale_c * pt.t_dot,
        )

    def scale_energy(pt: TrajectoryPoint, r_s: float) -> float:
        r_areal = pt.r / scale_c
        return (1.0 - r_s / r_areal) * (pt.t_dot / scale_c)

    return {
        "areal_r": ChartSpec(
            name="areal_r",
            description="Schwarzschild areal coordinate r",
            preserves_areal_r=True,
            preserves_killing_time=True,
            areal_to_chart_r=areal_r_id,
            chart_to_areal_r=areal_r_id,
            transform_point=areal_transform,
            covariant_energy=areal_energy,
        ),
        "isotropic": ChartSpec(
            name="isotropic",
            description="Isotropic Schwarzschild chart r = r_bar * (1 + r_s/(4*r_bar))^2",
            preserves_areal_r=False,
            preserves_killing_time=True,
            areal_to_chart_r=iso_from_areal,
            chart_to_areal_r=iso_to_areal,
            transform_point=iso_transform,
            covariant_energy=iso_energy,
        ),
        "gullstrand_painleve": ChartSpec(
            name="gullstrand_painleve",
            description="Gullstrand-Painleve time-radial mixed chart (g_rr = -1)",
            preserves_areal_r=True,
            preserves_killing_time=False,
            areal_to_chart_r=areal_r_id,
            chart_to_areal_r=areal_r_id,
            transform_point=gp_transform,
            covariant_energy=gp_energy,
        ),
        "smooth_diffeo": ChartSpec(
            name="smooth_diffeo",
            description=f"Smooth radial diffeomorphism r_tilde = r + {diffeo_a}*r^2",
            preserves_areal_r=False,
            preserves_killing_time=True,
            areal_to_chart_r=diffeo_from_areal,
            chart_to_areal_r=diffeo_to_areal,
            transform_point=diffeo_transform,
            covariant_energy=diffeo_energy,
        ),
        "global_scale": ChartSpec(
            name="global_scale",
            description=f"Unknown global scale rescaling r -> {scale_c}*r, t -> {scale_c}*t",
            preserves_areal_r=False,
            preserves_killing_time=True,
            areal_to_chart_r=scale_from_areal,
            chart_to_areal_r=scale_to_areal,
            transform_point=scale_transform,
            covariant_energy=scale_energy,
        ),
    }


def _mean_rel_std(series_list: list[list[float]]) -> float:
    """Compute mean intra-trajectory relative standard deviation."""
    rel_stds: list[float] = []
    for vals in series_list:
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        rel_stds.append(math.sqrt(var_v) / abs(mean_v))
    return sum(rel_stds) / len(rel_stds)


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Return (mean, sample std) across seeds."""
    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_val, std_val


def transform_trajectories(
    areal_trajectories: list[list[TrajectoryPoint]],
    chart: ChartSpec,
    *,
    r_s: float = DEFAULT_R_S,
) -> list[list[TrajectoryPoint]]:
    """Transform areal-chart trajectories into ``chart`` coordinates."""
    return [
        [chart.transform_point(pt, r_s) for pt in traj] for traj in areal_trajectories
    ]


def evaluate_seed_in_chart(
    chart: ChartSpec,
    areal_trajectories: list[list[TrajectoryPoint]],
    *,
    r_s: float = DEFAULT_R_S,
) -> dict[str, float]:
    """Run the world-model learner on one seed in ``chart`` and compute metrics."""
    chart_trajectories = transform_trajectories(areal_trajectories, chart, r_s=r_s)

    p_ang, l_rel_std = discover_angular_invariant(chart_trajectories)
    weights, energy_rel_std = discover_optical_slowdown_and_energy(chart_trajectories)

    f_max_abs_err = max(
        abs(
            (
                1.0
                + weights[1] / chart.areal_to_chart_r(pt.r, r_s)
                + weights[2] / (chart.areal_to_chart_r(pt.r, r_s) ** 2)
            )
            - (1.0 - r_s / pt.r)
        )
        for traj in areal_trajectories
        for pt in traj
    )

    pullback_l = [
        [(chart.chart_to_areal_r(pt.r, r_s) ** 2) * pt.phi_dot for pt in traj]
        for traj in chart_trajectories
    ]
    pullback_e = [
        [chart.covariant_energy(pt, r_s) for pt in traj] for traj in chart_trajectories
    ]

    return {
        "p_ang": p_ang,
        "l_rel_std": l_rel_std,
        "f_max_abs_err": f_max_abs_err,
        "energy_rel_std": energy_rel_std,
        "w1": weights[1],
        "w2": weights[2],
        "r_s_raw": -weights[1],
        "pullback_l_rel_std": _mean_rel_std(pullback_l),
        "pullback_e_rel_std": _mean_rel_std(pullback_e),
    }


def _aggregate_arm(
    chart: ChartSpec,
    per_seed: dict[str, dict[str, float]],
    *,
    r_s: float,
) -> dict[str, Any]:
    """Aggregate per-seed metrics into mean +/- std and gauge-orbit flags."""
    metric_keys = (
        "p_ang",
        "l_rel_std",
        "f_max_abs_err",
        "energy_rel_std",
        "w1",
        "w2",
        "r_s_raw",
        "pullback_l_rel_std",
        "pullback_e_rel_std",
    )
    agg: dict[str, Any] = {
        "description": chart.description,
        "preserves_areal_r": chart.preserves_areal_r,
        "preserves_killing_time": chart.preserves_killing_time,
    }
    seed_runs = list(per_seed.values())
    for key in metric_keys:
        mean_v, std_v = _mean_std([run[key] for run in seed_runs])
        agg[f"{key}_mean"] = mean_v
        agg[f"{key}_std"] = std_v

    p_ang_identifiable = bool(abs(agg["p_ang_mean"] - 2.0) < 1e-4)
    lapse_identifiable = bool(agg["f_max_abs_err_mean"] < 2e-2)
    scale_degenerate = bool(
        abs(agg["r_s_raw_mean"] - r_s) > 0.1 * r_s and agg["f_max_abs_err_mean"] < 1e-10
    )
    shift_induced_bias = bool(
        not chart.preserves_killing_time and agg["f_max_abs_err_mean"] > 5e-2
    )
    pullback_conserved = bool(
        agg["pullback_l_rel_std_mean"] < 1e-12
        and agg["pullback_e_rel_std_mean"] < 1e-12
    )
    gauge_orbit_agrees = bool(
        lapse_identifiable
        and pullback_conserved
        and (p_ang_identifiable if chart.preserves_areal_r else True)
    )

    agg.update(
        {
            "p_ang_identifiable": p_ang_identifiable,
            "lapse_identifiable": lapse_identifiable,
            "scale_degenerate": scale_degenerate,
            "shift_induced_bias": shift_induced_bias,
            "pullback_invariants_conserved": pullback_conserved,
            "gauge_orbit_agrees": gauge_orbit_agrees,
            "per_seed": per_seed,
        }
    )
    return agg


def run_identifiability_arms(
    *,
    r_s: float = DEFAULT_R_S,
    diffeo_a: float = DEFAULT_DIFFEO_A,
    scale_c: float = DEFAULT_SCALE_C,
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    n_trajectories: int = 8,
    n_steps: int = 40,
) -> dict[str, Any]:
    """Run the 5-arm, 5-seed empirical identifiability study.

    All 5 coordinate/gauge arms share the exact same underlying Schwarzschild
    null-ray trajectories per seed (paired design).
    """
    seed_list = list(seeds)
    charts = build_chart_specs(diffeo_a=diffeo_a, scale_c=scale_c)
    trajectories_by_seed = {
        seed: generate_curved_brane_trajectories(
            r_s=r_s,
            n_trajectories=n_trajectories,
            n_steps=n_steps,
            seed=seed,
        )
        for seed in seed_list
    }

    arms: dict[str, dict[str, Any]] = {}
    for arm_name in ARM_NAMES:
        chart = charts[arm_name]
        per_seed = {
            str(seed): evaluate_seed_in_chart(
                chart,
                trajectories_by_seed[seed],
                r_s=r_s,
            )
            for seed in seed_list
        }
        arms[arm_name] = _aggregate_arm(chart, per_seed, r_s=r_s)

    zero_shift_arms = ("areal_r", "isotropic", "smooth_diffeo", "global_scale")
    summary = {
        "status": "derived",
        "identifiable": [
            "p_ang = 2.0 in charts preserving areal r up to scale (areal_r, gullstrand_painleve, global_scale)",
            (
                "Dimensionless lapse profile f(r) mapped back to areal r across zero-shift charts "
                f"(areal_r max_err={arms['areal_r']['f_max_abs_err_mean']:.2e}, "
                f"global_scale={arms['global_scale']['f_max_abs_err_mean']:.2e}, "
                f"isotropic={arms['isotropic']['f_max_abs_err_mean']:.2e}, "
                f"smooth_diffeo={arms['smooth_diffeo']['f_max_abs_err_mean']:.2e})"
            ),
            "Pulled-back Killing energy and areal angular momentum are conserved across all 5 charts (< 1e-12 relative std)",
        ],
        "degenerate": [
            f"Absolute Schwarzschild radius r_s vs global scale c in global_scale (recovered raw -w1 = {arms['global_scale']['r_s_raw_mean']:.4f} = c*r_s vs true r_s = {r_s:.4f})",
            "Individual 1/r^k expansion weights (w1, w2) are chart-dependent under nonlinear radial diffeomorphisms (isotropic w2 != 0, smooth_diffeo w2 != 0)",
        ],
        "ansatz_breaks": [
            "Fixed monomial ansatz r_chart^p * phi_dot is not diffeomorphism-covariant: p_ang shifts under nonlinear radial maps (isotropic and smooth_diffeo)",
            "Zero-shift Killing energy ansatz f_theta(r) * t_dot breaks in gullstrand_painleve because mixed time dt_GP introduces off-diagonal shift g_tr = -sqrt(r_s/r)",
        ],
        "gauge_orbit_agreement": {
            "zero_shift_lapse_maps_to_areal": all(
                arms[name]["lapse_identifiable"] for name in zero_shift_arms
            ),
            "scale_invariant_dimensionless_lapse": arms["global_scale"][
                "f_max_abs_err_mean"
            ]
            < 1e-12,
            "absolute_scale_identifiable": not arms["global_scale"]["scale_degenerate"],
            "monomial_p_ang_diffeo_invariant": (
                arms["isotropic"]["p_ang_identifiable"]
                and arms["smooth_diffeo"]["p_ang_identifiable"]
            ),
            "zero_shift_ansatz_gp_invariant": arms["gullstrand_painleve"][
                "lapse_identifiable"
            ],
            "pullback_invariants_conserved_all_arms": all(
                arms[name]["pullback_invariants_conserved"] for name in ARM_NAMES
            ),
        },
    }

    return {
        "study": "world_model_discovery_identifiability_arms",
        "status": "derived",
        "note": "Empirical multi-seed evaluation of world_model_discovery across 5 coordinate/gauge charts; NOT a formal proof.",
        "r_s_true": r_s,
        "diffeo_a": diffeo_a,
        "scale_c": scale_c,
        "seeds": seed_list,
        "n_trajectories": n_trajectories,
        "n_steps": n_steps,
        "arms": arms,
        "summary": summary,
    }


def format_summary_table(results: dict[str, Any]) -> str:
    """Format a human-readable summary table for the 5 identifiability arms."""
    seeds = results["seeds"]
    lines = [
        f"=== Identifiability & Gauge-Orbit Study ({len(seeds)} seeds, status={results['status'].upper()}) ===",
        (
            f"{'Arm':<20} {'p_ang (mean+/-std)':>22} {'f max_err (areal)':>22} "
            f"{'E_rel_std':>20} {'raw -w1':>10} {'Orbit':>7}"
        ),
        "-" * 107,
    ]
    for arm_name in ARM_NAMES:
        arm = results["arms"][arm_name]
        p_str = f"{arm['p_ang_mean']:.4f} +/- {arm['p_ang_std']:.2e}"
        f_str = f"{arm['f_max_abs_err_mean']:.2e} +/- {arm['f_max_abs_err_std']:.2e}"
        e_str = f"{arm['energy_rel_std_mean']:.2e} +/- {arm['energy_rel_std_std']:.2e}"
        w_str = f"{arm['r_s_raw_mean']:.4f}"
        orbit_str = "PASS" if arm["gauge_orbit_agrees"] else "BIAS"
        lines.append(
            f"{arm_name:<20} {p_str:>22} {f_str:>22} {e_str:>20} {w_str:>10} {orbit_str:>7}"
        )
    return "\n".join(lines)
