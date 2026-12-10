"""Run 6-arm head-to-head experiment screening across all 5 physical systems."""

from __future__ import annotations

import argparse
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
    """Execute head-to-head screening or 5-seed validation on GPU/CPU."""
    parser = argparse.ArgumentParser(description="Run SSWM experiment arms.")
    parser.add_argument(
        "--mode",
        choices=("screening", "5seed"),
        default="screening",
        help="screening: 2-seed 6-arm scan; 5seed: 5-seed validation of winner arms.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output JSON if matching config is found.",
    )
    args = parser.parse_args()

    device = resolve_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if args.mode == "5seed":
        seeds = [11, 22, 33, 44, 55]
        arm_names: list[str] | None = [
            "baseline",
            "capacity_res",
            "denoiser_t0",
            "cap_denoiser",
            "cap_denoiser_occ",
        ]
        out_name = "experiment_arms_5seed_results.json"
        label = "5-Seed Winner Validation"
    else:
        seeds = [11, 22]
        arm_names = [
            "baseline",
            "bptt_window",
            "capacity_res",
            "occam_anneal",
            "denoiser_t0",
            "combined",
        ]
        out_name = "experiment_arms_results.json"
        label = "6-Arm Head-to-Head Comparison"

    print(f"Running {label} ({args.mode}) on: {device} ({gpu_name})", flush=True)

    epochs = 120
    noise_std = 1e-2
    systems = [
        "Schwarzschild",
        "Kerr",
        "ThickBrane5D",
        "DoublePendulum",
        "Orbital5D_3DOF",
    ]

    out_path = Path(__file__).resolve().parent / out_name
    ckpt_path = Path(__file__).resolve().parent / f".arm_checkpoint_{args.mode}.json"
    results: dict[str, dict[str, dict[str, float]]] = {}
    raw_runs: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    if args.resume and ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (
            ckpt.get("mode") == args.mode
            and ckpt.get("seeds") == seeds
            and ckpt.get("epochs") == epochs
            and ckpt.get("noise_std") == noise_std
            and ckpt.get("arm_names") == arm_names
        ):
            raw_runs = dict(ckpt.get("raw_runs", {}))
            print(
                f"Resuming from {ckpt_path.name} with systems: "
                f"{ {k: list(v.keys()) for k, v in raw_runs.items()} }",
                flush=True,
            )

    t0 = time.perf_counter()
    for sys_name in systems:
        sys_raw = raw_runs.setdefault(sys_name, {})
        t_sys = time.perf_counter()
        for s in seeds:
            s_key = str(s)
            if s_key in sys_raw:
                print(
                    f"  Skipping {sys_name} seed={s} (already checkpointed)", flush=True
                )
                continue
            t_seed = time.perf_counter()
            sys_raw[s_key] = evaluate_experiment_arms_run(
                sys_name,
                noise_std=noise_std,
                seed=s,
                epochs=epochs,
                device=device,
                arm_names=arm_names,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ckpt_payload = {
                "mode": args.mode,
                "seeds": seeds,
                "epochs": epochs,
                "noise_std": noise_std,
                "arm_names": arm_names,
                "raw_runs": raw_runs,
            }
            ckpt_path.write_text(
                json.dumps(ckpt_payload, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"  Checkpointed {sys_name} seed={s} in {time.perf_counter() - t_seed:.2f}s",
                flush=True,
            )

        runs = [sys_raw[str(s)] for s in seeds]
        results[sys_name] = _aggregate(runs)
        elapsed_so_far = time.perf_counter() - t0
        payload = {
            "mode": args.mode,
            "device": str(device),
            "gpu_name": gpu_name,
            "seeds": seeds,
            "epochs": epochs,
            "noise_std": noise_std,
            "arm_names": arm_names,
            "wall_clock_seconds": elapsed_so_far,
            "systems": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"Completed {sys_name} ({len(seeds)} seeds, {epochs} ep) in "
            f"{time.perf_counter() - t_sys:.2f}s",
            flush=True,
        )

    if ckpt_path.exists():
        ckpt_path.unlink()

    elapsed = time.perf_counter() - t0

    print(f"\nExperiment arms completed in {elapsed:.2f}s. Saved to {out_path}")
    print(f"\n=== {label} (sigma = 1e-2, {len(seeds)} seeds, 120 epochs) ===")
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
