"""Run 600-epoch dense K=15 rollout 5-seed GPU scaling benchmark on RTX 5070."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.general_world_model import (  # noqa: E402
    evaluate_single_run,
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
    """Run 600-epoch, K=15 dense-rollout 5-seed benchmark on CUDA GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Running 600-epoch K=15 GPU scaling on: {device} ({gpu_name})", flush=True)

    seeds = [11, 22, 33, 44, 55]
    systems = ["Schwarzschild", "Kerr"]
    t0 = time.perf_counter()

    results: dict[str, dict[str, dict[str, float]]] = {}
    for sys_name in systems:
        t_sys = time.perf_counter()
        runs = [
            evaluate_single_run(
                sys_name,
                noise_std=1e-2,
                seed=s,
                epochs=600,
                device=device,
                k_rollout=15,
                roll_every=10,
            )
            for s in seeds
        ]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        results[sys_name] = _aggregate(runs)
        print(
            f"Completed 5-seed 600-ep K=15 {sys_name} in {time.perf_counter() - t_sys:.2f}s",
            flush=True,
        )

    total_time = time.perf_counter() - t0
    payload = {
        "device": str(device),
        "gpu_name": gpu_name,
        "epochs": 600,
        "k_rollout": 15,
        "noise_std": 1e-2,
        "seeds": seeds,
        "wall_clock_seconds": total_time,
        "results": results,
    }
    out_path = Path(__file__).resolve().parent / "benchmark_gpu_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nGPU scaling benchmark completed in {total_time:.2f}s. Saved to {out_path}"
    )
    for sys_name, models in results.items():
        print(f"\n[{sys_name} - 600ep K=15]")
        for m_name, stats in models.items():
            print(
                f"  {m_name:<32} OOD MSE: {stats['ood_mse_mean']:.2e} +/- {stats['ood_mse_std']:.2e} | "
                f"|dE/E|: {stats['energy_drift_mean']:.2e} +/- {stats['energy_drift_std']:.2e}"
            )


if __name__ == "__main__":
    main()
