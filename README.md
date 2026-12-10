<h1 align="center">foliation-light-unification</h1>

<p align="center">
  <em>Higher-dimensional light kinematics · 11D foliation unification · Self-supervised neural world-model discovery</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python >= 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.15" />
  <img src="https://img.shields.io/badge/LaTeX-pdflatex%20%2B%20biber-008080?style=for-the-badge&logo=latex&logoColor=white" alt="LaTeX" />
  <img src="https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions" />
  <img src="https://img.shields.io/badge/License-MIT-FE428E?style=for-the-badge" alt="MIT License" />
</p>

---

This repository pairs two theoretical physics manuscripts (published in [`mujakayadan/papers`](https://github.com/mujakayadan/papers)) with a reproducible Python 3.12 and PyTorch codebase. It formalizes higher-dimensional static-light and foliation-induced time hypotheses, proves their exact astrophysical and quantum-optical no-go boundaries, and benchmarks a self-supervised neural world model that discovers conservation laws and gravitational optical slowdown directly from noisy trajectories without hardcoded PDEs.

## What is inside

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>5D Static Foliation Electrodynamics</h3>
      <p>Formalizes static higher-dimensional light, relational Page-Wootters time, quantum-optical no-go bounds (<code>g^(2)(0) = 0</code>, Bell nonlocality), LHAASO/Fermi-LAT/MAGIC GRB limits, and the 11D <code>Diff_F</code> unification roadmap.</p>
      <p><a href="https://github.com/mujakayadan/papers/tree/main/papers/foliation-light-5d-sfed"><code>mujakayadan/papers/foliation-light-5d-sfed</code></a> · <a href="https://doi.org/10.5281/zenodo.24988093">DOI: 10.5281/zenodo.24988093</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>11D Foliation-Preserving Unification</h3>
      <p>Derives <code>K_7/Z_2</code> orbifold anomaly cancellation, 1-loop Horava-Lifshitz RG flow, curved-sphere double piercing, Schwarzschild Shapiro delay, and a 5-system PyTorch neural world-model benchmark.</p>
      <p><a href="https://github.com/mujakayadan/papers/tree/main/papers/foliation-unification-11d"><code>mujakayadan/papers/foliation-unification-11d</code></a> · <a href="https://doi.org/10.5281/zenodo.24988095">DOI: 10.5281/zenodo.24988095</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Self-Supervised Neural World Model</h3>
      <p>Compares <code>BaselineMLP</code>, <code>PINN</code>, <code>SymplecticHNN</code>, and <code>SelfSupervisedWorldModel</code> / <code>GeneralSelfSupervisedWorldModel</code> (zero hardcoded PDEs, coordinate-free) across 4 physical systems and 5 seeds.</p>
      <p><a href="src/foliation_light_unification/neural_world_model.py"><code>neural_world_model.py</code></a> · <a href="src/foliation_light_unification/general_world_model.py"><code>general_world_model.py</code></a> · <a href="experiments/run_sota_benchmark.py"><code>run_sota_benchmark.py</code></a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Analytical &amp; Numerical Verification</h3>
      <p>Verifies SI dimensional consistency, high-precision astrophysical GRB bounds, 1PN/2PN Shapiro delays, and 4D Standard Model anomaly sums across all 13 theorem suites in pytest.</p>
      <p><a href="src/foliation_light_unification/verify_5d_sfed.py"><code>verify_5d_sfed.py</code></a> · <a href="src/foliation_light_unification/verify_11d_unification.py"><code>verify_11d_unification.py</code></a></p>
    </td>
  </tr>
</table>

## Neural world-model benchmark

All four PyTorch models are trained on weak-field curved-brane null trajectories (`r_0 in [4, 8] r_s`) and evaluated **out-of-distribution** in the strong-curvature regime (`r_0 in [2.2, 3.8] r_s`). Full JSON metrics live in [`experiments/benchmark_results.json`](experiments/benchmark_results.json).

| Model | Hardcoded PDEs | OOD MSE (`sigma = 0`) | Energy Drift (`sigma = 0`) | OOD MSE (`sigma = 1e-2`) | Energy Drift (`sigma = 1e-2`) | Metric MAE (`sigma = 0`) |
| --- | --- | --- | --- | --- | --- | --- |
| `BaselineMLP` | No | `1.28e-04` | `3.11e-02` | `9.79e-05` | `3.77e-02` | `n/a` |
| `PINN` | Yes | `1.29e-04` | `2.80e-02` | `6.48e-05` | `3.16e-02` | `n/a` |
| `SymplecticHNN` | No (Hamiltonian prior) | `3.91e-04` | `1.39e-02` | `4.44e-04` | **`1.37e-02`** | `n/a` |
| `SelfSupervisedWorldModel` | No (invariant loss) | **`3.19e-06`** | **`2.17e-03`** | **`1.95e-05`** | `1.48e-02` | `1.96e-03` |

### 5-System 5-Seed Coordinate-Free d-DOF SOTA Benchmark (`sigma = 1e-2`)

[`general_world_model.py`](src/foliation_light_unification/general_world_model.py) generalizes to arbitrary `dof` via Cholesky SPD metrics (`torch.linalg.solve`), removes the `1/r` ansatz, and operates across 5 physical systems (including 3-DOF `Orbital5D_3DOF`) and 5 seeds (`mean +/- std`, full JSON in [`experiments/benchmark_sota_results.json`](experiments/benchmark_sota_results.json)). `GeneralSelfSupervisedWorldModel` ranks #1 on energy drift across all 5 systems, and on a 500-step Symplectic Velocity-Verlet `DoublePendulum` rollout achieves `(5.41 +/- 1.42)e-01` drift and `85.6 +/- 39.1` MSE (vs. `SymplecticHNN` `304.9 +/- 67.6` MSE).

| System (`dof`) | Model | OOD MSE (`mean +/- std`) | Energy Drift (`mean +/- std`) |
| --- | --- | --- | --- |
| Schwarzschild (`2`) | `BaselineMLP` | `(1.11 +/- 0.46)e-03` | `(3.11 +/- 1.12)e-02` |
| Schwarzschild (`2`) | `PINN` | `(1.06 +/- 0.41)e-03` | `(3.46 +/- 1.07)e-02` |
| Schwarzschild (`2`) | `SymplecticHNN` | **`(8.02 +/- 2.88)e-04`** | `(2.71 +/- 0.58)e-02` |
| Schwarzschild (`2`) | `GeneralSelfSupervisedWorldModel` (Ours) | `(1.00 +/- 0.25)e-03` | **`(2.52 +/- 0.57)e-02`** |
| Kerr (`a=0.7M`, `2`) | `PINN` | **`(1.33 +/- 0.38)e-03`** | `(1.80 +/- 0.40)e-02` |
| Kerr (`a=0.7M`, `2`) | `GeneralSelfSupervisedWorldModel` (Ours) | `(1.74 +/- 0.18)e-03` | **`(1.40 +/- 0.37)e-02`** |
| ThickBrane5D (`2`) | `PINN` | `(2.38 +/- 0.52)e-02` | `(4.41 +/- 0.90)e-02` |
| ThickBrane5D (`2`) | `GeneralSelfSupervisedWorldModel` (Ours) | **`(1.02 +/- 0.11)e-02`** | **`(4.08 +/- 1.42)e-02`** |
| DoublePendulum (`2`) | `BaselineMLP` | **`(1.72 +/- 0.27)e-01`** | `(2.06 +/- 0.14)e-01` |
| DoublePendulum (`2`) | `GeneralSelfSupervisedWorldModel` (Ours) | `(9.68 +/- 2.92)e-01` | **`(1.63 +/- 0.42)e-01`** |
| Orbital5D_3DOF (`3`) | `BaselineMLP` | `(1.51 +/- 0.75)e-02` | `(1.77 +/- 0.73)e-01` |
| Orbital5D_3DOF (`3`) | `SymplecticHNN` | `(2.77 +/- 1.44)e-02` | `(1.22 +/- 0.52)e-01` |
| Orbital5D_3DOF (`3`) | `GeneralSelfSupervisedWorldModel` (Ours) | **`(7.54 +/- 4.15)e-03`** | **`(1.20 +/- 0.46)e-01`** |

## Quick start

Managed with [uv](https://docs.astral.sh/uv/) and Python `>= 3.12`.

```shell
# 1. Install dependencies and git hooks
uv sync
uv run pre-commit install

# 2. Run all theorem verifications and the discovery demo
uv run python src/foliation_light_unification/main.py

# 3. Run the 4-way PyTorch benchmark and 4-system 5-seed SOTA benchmark
uv run python experiments/run_benchmark.py
uv run python experiments/run_sota_benchmark.py

# 4. Run lint, typecheck, and pytest suite
uv run ruff check . && uv run ty check && uv run pytest
```

## Architecture and pipeline

Analytical theorem verifications and PyTorch world-model benchmarks feed the canonical manuscripts published in [`mujakayadan/papers`](https://github.com/mujakayadan/papers).

```mermaid
flowchart LR
  A[Trajectory & Theory Suites] --> B[verify_5d_sfed.py / verify_11d_unification.py]
  A --> C[neural_world_model.py + run_benchmark.py]
  B --> D[foliation-light-5d-sfed]
  C --> E[foliation-unification-11d]
  D --> F[mujakayadan/papers]
  E --> F
  F -->|repository_dispatch: paper-updated| G[blog]
```

## Repository layout

```text
foliation-light-unification/
├── .github/workflows/
│   └── ci.yml                              # Lint, typecheck, and pytest on PRs and main
├── docs/theory/
│   ├── sfed-5d-literature-audit.md         # 5D-SFED literature audit and guardrails
│   ├── sfed-5d-theory-formulation.md       # 5D-SFED theorem statements and proofs
│   ├── unification-11d-literature-audit.md # 11D unification literature audit
│   └── unification-11d-theory-formulation.md # 11D orbifold, Shapiro, and discovery notes
├── experiments/
│   ├── run_benchmark.py                    # 4-way PyTorch OOD and noise benchmark runner
│   ├── benchmark_results.json              # Recorded metrics across sigma in {0, 1e-3, 1e-2}
│   ├── run_sota_benchmark.py               # 4-system 5-seed coordinate-free SOTA runner
│   └── benchmark_sota_results.json         # 4-system 5-seed mean/std and ablation results
├── src/foliation_light_unification/
│   ├── main.py                             # CLI entrypoint running verifications + discovery
│   ├── general_world_model.py              # GeneralSelfSupervisedWorldModel (zero 1/r ansatz)
│   ├── neural_world_model.py               # BaselineMLP, PINN, SymplecticHNN, SelfSupervisedWorldModel
│   ├── verify_5d_sfed.py                   # 5D-SFED dimensional, GRB, and hierarchy checks
│   ├── verify_11d_unification.py           # 11D anomaly, RG, piercing, and Shapiro checks
│   └── world_model_discovery.py            # Pure-Python self-supervised invariant discovery demo
└── tests/
    ├── test_neural_world_model.py          # PyTorch dataset, OOD, and metric-recovery tests
    ├── test_smoke.py                       # CLI smoke tests
    └── test_theory_verifications.py        # Theorem suite verification tests
```

<details>
<summary>Development details, agent setup, and template updates</summary>

- **Pre-commit hooks.** Run `uv run pre-commit run --all-files` to execute `ruff`, `ruff-format`, `ty`, `uv-lock`, and file-hygiene checks.
- **Agent guidance.** Shared instructions live in [`AGENTS.md`](AGENTS.md), with client configs for Cursor, Claude Code, and Codex.
- **Template updates.** Pull upstream Copier template improvements after committing local changes:

```shell
uvx copier update --trust
```

</details>
