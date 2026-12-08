"""Run the NeurIPS/ICML-grade neural world-model benchmark across noise levels."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.neural_world_model import train_and_evaluate  # noqa: E402


def main() -> None:
    """Run benchmark for noise levels {0, 1e-3, 1e-2} and save JSON."""
    t0 = time.perf_counter()
    noise_levels = [0.0, 1e-3, 1e-2]
    all_results: dict[str, dict[str, dict[str, float | None]]] = {}

    for sigma in noise_levels:
        res = train_and_evaluate(noise_std=sigma, epochs=180, seed=42)
        clean_res: dict[str, dict[str, float | None]] = {}
        for model_name, metrics in res.items():
            clean_res[model_name] = {
                k: (None if math.isnan(v) else v) for k, v in metrics.items()
            }
        all_results[f"sigma_{sigma:g}"] = clean_res

    out_path = Path(__file__).resolve().parent / "benchmark_results.json"
    out_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0

    print(f"Benchmark completed in {elapsed:.2f}s. Saved to {out_path}")
    print(
        f"{'Noise':<10} {'Model':<26} {'OOD MSE':>10} {'|dE/E|':>10} "
        f"{'|dL/L|':>10} {'Metric MAE':>12}"
    )
    print("-" * 82)
    for sigma_key, models in all_results.items():
        for model_name, m in models.items():
            mae_str = f"{m['metric_mae']:.2e}" if m["metric_mae"] is not None else "N/A"
            print(
                f"{sigma_key:<10} {model_name:<26} {m['ood_mse']:>10.2e} "
                f"{m['energy_drift']:>10.2e} {m['ang_mom_drift']:>10.2e} {mae_str:>12}"
            )


if __name__ == "__main__":
    main()
