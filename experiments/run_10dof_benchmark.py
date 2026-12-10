"""Run 10-DOF (20D phase-space) FPUT10D benchmark and JVP scaling study."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.general_world_model import (  # noqa: E402
    GeneralSelfSupervisedWorldModel,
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


def _ref_loop_predict_accel(
    model: GeneralSelfSupervisedWorldModel, q: torch.Tensor, q_dot: torch.Tensor
) -> torch.Tensor:
    """Reference O(dof) loop implementation for wall-clock speedup benchmarking."""
    with torch.enable_grad():
        q_r = q.detach().requires_grad_(True)
        m_mat, a_vec, v_pot = model._metric_potential(q_r)
        kin = 0.5 * torch.einsum("...i,...ij,...j->...", q_dot, m_mat, q_dot)
        lag = kin + (a_vec * q_dot).sum(dim=-1) - v_pot
        dl_dq = torch.autograd.grad(lag.sum(), q_r, create_graph=True)[0]

        p_mom = torch.einsum("...ij,...j->...i", m_mat, q_dot) + a_vec
        coriolis = []
        for k in range(model.dof):
            dp_k_dq = torch.autograd.grad(p_mom[..., k].sum(), q_r, create_graph=True)[
                0
            ]
            coriolis.append((dp_k_dq * q_dot).sum(dim=-1))
        rhs = dl_dq - torch.stack(coriolis, dim=-1)
        if model.dof == 2:
            a00 = m_mat[..., 0, 0]
            a01 = m_mat[..., 0, 1]
            a11 = m_mat[..., 1, 1]
            det = (a00 * a11 - a01**2).clamp(min=1e-6)
            return torch.stack(
                [
                    (a11 * rhs[..., 0] - a01 * rhs[..., 1]) / det,
                    (-a01 * rhs[..., 0] + a00 * rhs[..., 1]) / det,
                ],
                dim=-1,
            )
        return torch.linalg.solve(m_mat, rhs.unsqueeze(-1)).squeeze(-1)


def benchmark_jvp_speedup(
    device: torch.device, dofs: tuple[int, ...] = (2, 3, 10), iters: int = 8
) -> dict[str, dict[str, float]]:
    """Measure forward+backward wall-clock speedup of O(1) JVP vs O(dof) loop."""
    timings: dict[str, dict[str, float]] = {}
    for dof in dofs:
        torch.manual_seed(dof)
        model = GeneralSelfSupervisedWorldModel(dof=dof).to(device)
        q = torch.randn(16, 20, dof, device=device)
        qd = torch.randn(16, 20, dof, device=device)

        # Warmup
        for fn in (
            model.predict_accel,
            lambda x, v, m=model: _ref_loop_predict_accel(m, x, v),
        ):
            model.zero_grad()
            (fn(q, qd) ** 2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            model.zero_grad()
            (_ref_loop_predict_accel(model, q, qd) ** 2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ref_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            model.zero_grad()
            (model.predict_accel(q, qd) ** 2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        jvp_ms = (time.perf_counter() - t0) * 1000.0 / iters

        timings[f"dof_{dof}"] = {
            "ref_loop_ms": ref_ms,
            "jvp_ms": jvp_ms,
            "speedup": ref_ms / max(jvp_ms, 1e-9),
        }
    return timings


def main() -> None:
    """Execute 3-seed FPUT10D (20D phase space) benchmark and save JSON results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Running 10-DOF FPUT10D benchmark on: {device} ({gpu_name})", flush=True)

    jvp_timings = benchmark_jvp_speedup(device=device)
    print("\n=== JVP vs Reference Loop Speedup (single predict_accel fwd+bwd) ===")
    for k, stats in jvp_timings.items():
        print(
            f"  {k:<8} ref={stats['ref_loop_ms']:.2f}ms | jvp={stats['jvp_ms']:.2f}ms | "
            f"speedup={stats['speedup']:.2f}x",
            flush=True,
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
            "FPUT10D",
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
            f"Completed FPUT10D seed={s} in {time.perf_counter() - t_s:.2f}s",
            flush=True,
        )

    total_time = time.perf_counter() - t0
    aggregated = _aggregate(runs)
    payload = {
        "system": "FPUT10D",
        "dof": 10,
        "phase_space_dim": 20,
        "device": str(device),
        "gpu_name": gpu_name,
        "epochs": epochs,
        "noise_std": noise_std,
        "seeds": seeds,
        "arm_names": arm_names,
        "wall_clock_seconds": total_time,
        "jvp_speedup": jvp_timings,
        "per_seed_runs": {str(s): r for s, r in zip(seeds, runs, strict=True)},
        "results": aggregated,
    }
    out_path = Path(__file__).resolve().parent / "benchmark_10dof_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n10-DOF FPUT10D benchmark completed in {total_time:.2f}s. Saved to {out_path}"
    )
    print(
        "\n=== FPUT10D (10-DOF / 20D Phase Space, sigma=1e-2, 3 seeds, 120 epochs) ==="
    )
    for m_name, stats in aggregated.items():
        print(
            f"  {m_name:<32} OOD MSE: {stats['ood_mse_mean']:.2e} +/- {stats['ood_mse_std']:.2e} | "
            f"|dE/E|: {stats['energy_drift_mean']:.2e} +/- {stats['energy_drift_std']:.2e}"
        )


if __name__ == "__main__":
    main()
