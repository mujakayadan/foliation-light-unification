"""Run 10-DOF (20D phase-space) 1+1D nonlinear Klein-Gordon (phi^4) field benchmark."""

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
)


def _aggregate(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Compute mean and std across seeds for each model."""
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
    """Execute 3-seed KleinGordon10D (20D phase space) benchmark and save JSON results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"Running 10-DOF KleinGordon10D benchmark on: {device} ({gpu_name})", flush=True
    )

    seeds = [11, 22, 33]
    epochs = 120
    noise_std = 1e-2
    arm_names = ["baseline", "cap_denoiser", "cap_denoiser_occ"]
    t0 = time.perf_counter()
    runs: list[dict[str, dict[str, float]]] = []
    for s in seeds:
        t_s = time.perf_counter()
        run = evaluate_experiment_arms_run(
            "KleinGordon10D",
            noise_std=noise_std,
            seed=s,
            epochs=epochs,
            device=device,
            arm_names=arm_names,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        runs.append(run)
        print(
            f"Completed KleinGordon10D seed={s} in {time.perf_counter() - t_s:.2f}s",
            flush=True,
        )

    total_time = time.perf_counter() - t0
    aggregated = _aggregate(runs)
    payload = {
        "system": "KleinGordon10D",
        "dof": 10,
        "phase_space_dim": 20,
        "pde": "phi_tt - c^2 phi_xx + m^2 phi + g phi^3 = 0 (10-site periodic lattice)",
        "parameters": {
            "c_wave": 1.0,
            "mass": 0.8,
            "g_phi4": 1.0,
            "dx": 1.0,
            "dt": 0.04,
        },
        "device": str(device),
        "gpu_name": gpu_name,
        "epochs": epochs,
        "noise_std": noise_std,
        "seeds": seeds,
        "arm_names": arm_names,
        "wall_clock_seconds": total_time,
        "per_seed_runs": {str(s): r for s, r in zip(seeds, runs, strict=True)},
        "results": aggregated,
    }
    out_path = (
        Path(__file__).resolve().parent / "benchmark_klein_gordon_10dof_results.json"
    )
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n10-DOF KleinGordon10D benchmark completed in {total_time:.2f}s. Saved to {out_path}"
    )
    print(
        "\n=== KleinGordon10D (10-DOF / 20D Phase Space, sigma=1e-2, 3 seeds, 120 epochs) ==="
    )
    for m_name, stats in aggregated.items():
        print(
            f"  {m_name:<32} OOD MSE: {stats['ood_mse_mean']:.2e} +/- {stats['ood_mse_std']:.2e} | "
            f"|dE/E|: {stats['energy_drift_mean']:.2e} +/- {stats['energy_drift_std']:.2e}"
        )


if __name__ == "__main__":
    main()
