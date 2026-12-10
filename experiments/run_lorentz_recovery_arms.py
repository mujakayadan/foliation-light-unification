"""Run Lorentz-recovery rescue arms and save JSON results."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foliation_light_unification.lorentz_recovery_arms import (  # noqa: E402
    run_lorentz_recovery_arms,
)


def _print_summary(results: dict[str, Any]) -> None:
    """Print clean summary table of all three Lorentz-recovery rescue arms."""
    arms = results["arms"]
    print("\n=== LORENTZ RECOVERY RESCUE ARMS SUMMARY ===")
    print(f"{'Arm':<26} {'Status':<16} {'Key Quantitative Finding'}")
    print("-" * 100)

    a1 = arms["emergent_lorentz_matter"]
    n_lhaaso = a1["required_efolds_from_delta_c_1"]["alpha_0.1"]["lhaaso_grb221009a_n1"]
    r_me = a1["suppression_over_physical_hierarchies"]["alpha_0.1"][
        "ratio_pl_to_me_52efolds"
    ]
    print(
        f"{'emergent_lorentz_matter':<26} {'REFUTED':<16} "
        f"51.5 e-folds -> ratio={r_me:.3f}; LHAASO needs N={n_lhaaso:.2e} e-folds"
    )

    a2 = arms["susy_suppression"]
    max_r_cg = a2["max_m_susy_over_m_star_by_bound"]["coleman_glashow_matter"]
    print(
        f"{'susy_suppression':<26} {'MATTER-VIABLE':<16} "
        f"m_SUSY/M_* <= {max_r_cg:.1e} (matter); khronon SUSY obstructed (arXiv:1109.4495)"
    )

    a3 = arms["strong_coupling_scale"]
    v3 = a3["source_validation"]
    a_grb = a3["implied_alpha_and_lam_floors"]["grb_universal_1e10gev"][
        "alpha_and_lam_minus_1_min"
    ]
    print(
        f"{'strong_coupling_scale':<26} {'NO-GO_LAM->1':<16} "
        f"Lambda_SC(4e-7)={v3['nonproj_lambda_at_alpha_4e7_gev']:.2e} GeV; "
        f"M_*>1e10 GeV => alpha>= {a_grb:.2e}; proj M_*<={v3['proj_m_star_max_ev']:.2e} eV"
    )

    print("\nOverall verdict:")
    for k, val in results["overall_ir_lorentz_recovery"].items():
        print(f"  {k}: {val}")


def main() -> None:
    """Execute Lorentz-recovery rescue arms, print table, and write JSON."""
    t0 = time.perf_counter()
    results = run_lorentz_recovery_arms()
    elapsed = time.perf_counter() - t0
    results["elapsed_seconds"] = elapsed

    out_path = Path(__file__).resolve().parent / "lorentz_recovery_arms_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    _print_summary(results)
    print(f"\nCompleted in {elapsed:.4f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
