"""Run the 5-arm, 5-seed empirical identifiability study for world_model_discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.identifiability_arms import (  # noqa: E402
    DEFAULT_DIFFEO_A,
    DEFAULT_R_S,
    DEFAULT_SCALE_C,
    DEFAULT_SEEDS,
    format_summary_table,
    run_identifiability_arms,
)


def main() -> None:
    """Execute the 5-arm identifiability study, save JSON, and print summary."""
    parser = argparse.ArgumentParser(
        description="Run 5-arm, 5-seed world_model_discovery identifiability study."
    )
    parser.add_argument("--r-s", type=float, default=DEFAULT_R_S)
    parser.add_argument("--diffeo-a", type=float, default=DEFAULT_DIFFEO_A)
    parser.add_argument("--scale-c", type=float, default=DEFAULT_SCALE_C)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "identifiability_arms_results.json",
    )
    args = parser.parse_args()

    results = run_identifiability_arms(
        r_s=args.r_s,
        diffeo_a=args.diffeo_a,
        scale_c=args.scale_c,
        seeds=DEFAULT_SEEDS,
    )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Saved identifiability results to {args.output}")
    print(format_summary_table(results))
    print("\n[DERIVED] Identifiable across gauge orbit:")
    for item in results["summary"]["identifiable"]:
        print(f"  + {item}")
    print("\n[DERIVED] Degenerate without external prior:")
    for item in results["summary"]["degenerate"]:
        print(f"  - {item}")
    print("\n[DERIVED] Learner ansatz non-covariance:")
    for item in results["summary"]["ansatz_breaks"]:
        print(f"  ! {item}")


if __name__ == "__main__":
    main()
