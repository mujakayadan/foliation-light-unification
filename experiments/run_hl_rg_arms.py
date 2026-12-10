"""Run 1-loop Hořava–Lifshitz RG flow and khronon phenomenology experiment arms."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.hl_rg_flow import run_rg_arms  # noqa: E402


def _print_summary_table(results: dict[str, Any]) -> None:
    """Print clean ASCII tables summarizing validation gate and all 5 arms."""
    vg = results["validation_gate"]
    print("\n=== VALIDATION GATE (arXiv:2110.14688 & arXiv:1706.06809) ===")
    print(f"Gate Passed: {vg['passed']}")
    print(
        f"{'FP':<8} {'lam*':>10} {'u_s*':>12} {'bG/G^2':>10} "
        f"{'max_rel_err':>12} {'max|res|':>11} {'#UV_rel':>8} {'UV_lam':>7}"
    )
    print("-" * 84)
    for fp in vg["3p1_finite_fps"]:
        r = fp["refined"]
        print(
            f"{fp['name']:<8} {r['lam']:>10.6f} {r['us']:>12.4g} "
            f"{r['beta_gcal_over_gcal2']:>10.4f} {fp['max_rel_coord_diff']:>12.2e} "
            f"{fp['max_beta_residual']:>11.2e} {fp['n_uv_attractive_directions']:>8d} "
            f"{str(fp['uv_attractive_along_lam']):>7}"
        )

    fp21 = vg["2p1_fp"]
    print(
        f"(2+1)D FP: lam*={fp21['lam_star']:.6f}, "
        f"d(b_lam/G)/dlam={fp21['d_beta_lam_d_lam']:.6f} (exact {fp21['exact_d_beta_lam_d_lam']:.6f}), "
        f"bG/G^2={fp21['beta_gcal_over_gcal2']:.6f} (exact {fp21['exact_beta_gcal_over_gcal2']:.6f})"
    )

    arms = results["arms"]
    print("\n=== EXPERIMENT ARMS SUMMARY ===")
    print(f"{'Arm':<28} {'Key Outcome':<68}")
    print("-" * 98)

    a_toy = arms["toy_power_law"]
    print(
        f"{'toy_power_law (baseline)':<28} "
        f"b_lam={a_toy['b_lam']}, eps_IR={a_toy['eps_ir']:.3e}, c_s^2={a_toy['c_s_sq']:.6f}"
    )

    a_3p1 = arms["projectable_3p1_published"]
    s_3p1 = a_3p1["summary"]
    s_vals = [t["s_end"] for t in a_3p1["finite_fp_trajectories"]]
    print(
        f"{'projectable_3p1_published':<28} "
        f"20 rel. flows from FP1-4: all lam<1/3 (max d_lam={s_3p1['max_abs_lam_shift_from_finite_fps']:.2e}), "
        f"pert. lost at s in [{min(s_vals):.1f}, {max(s_vals):.1f}]; lam0=1.05,1.5 hit lam->1+ pole"
    )

    a_ir = arms["ir_lambda_stability"]
    print(
        f"{'ir_lambda_stability':<28} "
        f"d(beta_lam)/dlam < 0 on all {a_ir['n_grid_points_per_side']}x2 pts; "
        f"min={a_ir['min_d_beta_lam_d_lam_above_1']:.2e} (1/(lam-1)^2 pole)"
    )

    a_khr = arms["khronon_phenomenology"]
    db = a_khr["direct_bounds"]
    fc = a_khr["with_cherenkov_and_msc_gt_1mev"]
    print(
        f"{'khronon_phenomenology':<28} "
        f"{a_khr['n_allowed_direct']}/{a_khr['n_grid_points']} direct allowed "
        f"(all c_s^2>0: {a_khr['all_allowed_c_s_sq_positive']}); "
        f"c_s^2 in [{db['c_s_sq_min']:.2e}, {db['c_s_sq_max']:.2e}], "
        f"w/ Cherenkov+M_SC: [{fc['c_s_sq_min']:.2f}, {fc['c_s_sq_max']:.2e}]"
    )

    a_2p1 = arms["projectable_2p1_published"]
    t_below = a_2p1["trajectories"][0]
    print(
        f"{'projectable_2p1_published':<28} "
        f"below 15/14 -> lam={t_below['lam_end']:.4f}, G={t_below['gcal_end']:.2f} at s={t_below['s_end']:.2f}"
    )


def main() -> None:
    """Run all HL RG experiment arms, print summary, and save JSON."""
    t0 = time.perf_counter()
    results = run_rg_arms()
    elapsed = time.perf_counter() - t0
    results["elapsed_seconds"] = elapsed

    out_path = Path(__file__).resolve().parent / "hl_rg_arms_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    _print_summary_table(results)
    print(f"\nCompleted in {elapsed:.2f}s. Saved results to {out_path}")


if __name__ == "__main__":
    main()
