"""Run 6-arm head-to-head experiment screening across all 5 physical systems."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.general_world_model import (  # noqa: E402
    evaluate_experiment_arms_run,
    resolve_device,
)


def _aggregate(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Compute mean and std across seeds for each model/arm."""
    keys = list(runs[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        mses = np.array([r[k]["ood_mse"] for r in runs], dtype=np.float64)
        eds = np.array([r[k]["energy_drift"] for r in runs], dtype=np.float64)
        summary[k] = {
            "ood_mse_mean": float(mses.mean()),
            "ood_mse_std": float(mses.std(ddof=1)) if len(mses) > 1 else 0.0,
            "energy_drift_mean": float(eds.mean()),
            "energy_drift_std": float(eds.std(ddof=1)) if len(eds) > 1 else 0.0,
        }
    return summary


def main() -> None:
    """Execute 2-seed, 5-system, 6-arm head-to-head screening on GPU/CPU."""
    device = resolve_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Running 6-arm experiment screening on: {device} ({gpu_name})", flush=True)

    seeds = [11, 22]
    epochs = 120
    noise_std = 1e-2
    systems = [
        "Schwarzschild",
        "Kerr",
        "ThickBrane5D",
        "DoublePendulum",
        "Orbital5D_3DOF",
    ]

    t0 = time.perf_counter()
    results: dict[str, dict[str, dict[str, float]]] = {}
    for sys_name in systems:
        t_sys = time.perf_counter()
        runs = [
            evaluate_experiment_arms_run(
                sys_name,
                noise_std=noise_std,
                seed=s,
                epochs=epochs,
                device=device,
            )
            for s in seeds
        ]
        if device.type == "cuda":
            torch.cuda.synchronize()
        results[sys_name] = _aggregate(runs)
        print(
            f"Completed {sys_name} ({len(seeds)} seeds, {epochs} ep) in "
            f"{time.perf_counter() - t_sys:.2f}s",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    payload = {
        "device": str(device),
        "gpu_name": gpu_name,
        "seeds": seeds,
        "epochs": epochs,
        "noise_std": noise_std,
        "wall_clock_seconds": elapsed,
        "systems": results,
    }
    out_path = Path(__file__).resolve().parent / "experiment_arms_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nExperiment arms completed in {elapsed:.2f}s. Saved to {out_path}")
    print("\n=== 6-Arm Head-to-Head Comparison (sigma = 1e-2, 2 seeds, 120 epochs) ===")
    for sys_name, models in results.items():
        print(f"\n[{sys_name}]")
        print(f"  {'Model / Arm':<24} {'OOD MSE':>22}   {'|dE/E|':>22}")
        print(f"  {'-' * 24} {'-' * 22}   {'-' * 22}")
        for m_name, stats in models.items():
            mse_str = f"{stats['ood_mse_mean']:.2e} +/- {stats['ood_mse_std']:.2e}"
            ed_str = (
                f"{stats['energy_drift_mean']:.2e} +/- {stats['energy_drift_std']:.2e}"
            )
            print(f"  {m_name:<24} {mse_str:>22}   {ed_str:>22}")


if __name__ == "__main__":
    main()
