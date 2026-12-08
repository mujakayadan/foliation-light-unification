"""Run the 5-seed, 4-system SOTA benchmark and ablation study."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.general_world_model import (  # noqa: E402
    evaluate_ablation_run,
    evaluate_single_run,
)


def _aggregate(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Compute mean and std across seeds for each model/variant."""
    keys = list(runs[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        mses = np.array([r[k]["ood_mse"] for r in runs], dtype=np.float64)
        eds = np.array([r[k]["energy_drift"] for r in runs], dtype=np.float64)
        summary[k] = {
            "ood_mse_mean": float(mses.mean()),
            "ood_mse_std": float(mses.std(ddof=1)),
            "energy_drift_mean": float(eds.mean()),
            "energy_drift_std": float(eds.std(ddof=1)),
        }
    return summary


def main() -> None:
    """Execute 5-seed 4-system benchmark, noise sweep, and ablation study."""
    t0 = time.perf_counter()
    seeds = [11, 22, 33, 44, 55]
    systems = ["Schwarzschild", "Kerr", "ThickBrane5D", "DoublePendulum"]

    systems_results: dict[str, dict[str, dict[str, float]]] = {}
    for sys_name in systems:
        runs = [
            evaluate_single_run(sys_name, noise_std=1e-2, seed=s, epochs=280)
            for s in seeds
        ]
        systems_results[sys_name] = _aggregate(runs)
        print(f"Completed 5-seed system: {sys_name}", flush=True)

    # Noise robustness sweep on Kerr (frame-dragging) across sigma in {0, 1e-3, 1e-2, 1e-1}
    noise_results: dict[str, dict[str, dict[str, float]]] = {}
    for sigma in [0.0, 1e-3, 1e-2, 1e-1]:
        runs = [
            evaluate_single_run("Kerr", noise_std=sigma, seed=s, epochs=280)
            for s in seeds
        ]
        noise_results[f"sigma_{sigma:g}"] = _aggregate(runs)
        print(f"Completed 5-seed Kerr noise: sigma={sigma:g}", flush=True)

    # 5-arm Ablation study (5 seeds on ThickBrane5D + Kerr at sigma = 1e-2)
    ablation_results: dict[str, dict[str, dict[str, float]]] = {}
    for sys_name in ["ThickBrane5D", "Kerr"]:
        runs = [
            evaluate_ablation_run(sys_name, noise_std=1e-2, seed=s, epochs=280)
            for s in seeds
        ]
        ablation_results[sys_name] = _aggregate(runs)
        print(f"Completed 5-seed ablation: {sys_name}", flush=True)

    payload = {
        "seeds": seeds,
        "systems_sigma_1e-2": systems_results,
        "kerr_noise_sweep": noise_results,
        "ablations_sigma_1e-2": ablation_results,
    }
    out_path = Path(__file__).resolve().parent / "benchmark_sota_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0

    print(f"SOTA benchmark completed in {elapsed:.2f}s. Saved to {out_path}")
    print("\n=== 4-System 5-Seed Benchmark (sigma = 1e-2, mean +/- std) ===")
    for sys_name, models in systems_results.items():
        print(f"\n[{sys_name}]")
        for m_name, stats in models.items():
            print(
                f"  {m_name:<32} OOD MSE: {stats['ood_mse_mean']:.2e} +/- {stats['ood_mse_std']:.2e} | "
                f"|dE/E|: {stats['energy_drift_mean']:.2e} +/- {stats['energy_drift_std']:.2e}"
            )

    print("\n=== Ablation Study (sigma = 1e-2, 5 seeds) ===")
    for sys_name, variants in ablation_results.items():
        print(f"\n[{sys_name}]")
        for v_name, stats in variants.items():
            print(
                f"  {v_name:<24} OOD MSE: {stats['ood_mse_mean']:.2e} +/- {stats['ood_mse_std']:.2e} | "
                f"|dE/E|: {stats['energy_drift_mean']:.2e} +/- {stats['energy_drift_std']:.2e}"
            )


if __name__ == "__main__":
    main()
