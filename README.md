<h1 align="center">foliation-light-unification</h1>

<p align="center">
  <em>Higher-dimensional light kinematics · 11D foliation unification · Lean 4 formal proofs · Self-supervised neural world-model discovery</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python >= 3.12" />
  <img src="https://img.shields.io/badge/Lean%204-Mathlib-4B32C3?style=for-the-badge" alt="Lean 4 Mathlib" />
  <img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.15" />
  <img src="https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions" />
  <img src="https://img.shields.io/badge/License-MIT-FE428E?style=for-the-badge" alt="MIT License" />
</p>

---

This repository pairs two theoretical physics manuscripts (published in [`mujakayadan/papers`](https://github.com/mujakayadan/papers)) with a reproducible Python 3.12, Lean 4, and PyTorch codebase. It formalizes higher-dimensional static-light and foliation-induced time hypotheses, audits every claim in a machine-checked five-tier ledger ([`claim_ledger.py`](src/foliation_light_unification/claim_ledger.py)), proves core algebraic/kinematic/metric results in Lean 4, evaluates published Hořava–Lifshitz RG flows and multi-chart identifiability arms, and benchmarks a coordinate-free self-supervised neural world model (`GeneralSelfSupervisedWorldModel`) up to 10-DOF `FPUT10D` without hardcoded PDEs.

## What is inside

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>5D Static Foliation Electrodynamics</h3>
      <p>Formalizes static higher-dimensional light, relational Page–Wootters time, quantum-optical no-go bounds (<code>g^(2)(0) = 0</code>, Bell nonlocality), LHAASO/Fermi-LAT/MAGIC GRB limits, and the 11D <code>Diff_F</code> unification roadmap.</p>
      <p><a href="https://github.com/mujakayadan/papers/tree/main/papers/foliation-light-5d-sfed"><code>mujakayadan/papers/foliation-light-5d-sfed</code></a> · <a href="https://doi.org/10.5281/zenodo.24988092">DOI: 10.5281/zenodo.24988092</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>11D Foliation-Preserving Unification</h3>
      <p>Formalizes <code>K_7/Z_2</code> anomaly cancellation, 1-loop Hořava–Lifshitz RG flow arms, curved-sphere double piercing, Schwarzschild Shapiro delay, and multi-chart identifiability &amp; 10-DOF PyTorch world-model benchmarks.</p>
      <p><a href="https://github.com/mujakayadan/papers/tree/main/papers/foliation-unification-11d"><code>mujakayadan/papers/foliation-unification-11d</code></a> · <a href="https://doi.org/10.5281/zenodo.24988094">DOI: 10.5281/zenodo.24988094</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Lean 4 Formal Verification &amp; Claim Ledger</h3>
      <p>Zero-<code>sorry</code>, zero-<code>axiom</code> Mathlib proofs covering SM anomalies, dispersion/Minkowski/chord kinematics, Gullstrand–Painlevé flatness, khronon <code>c_s^2</code> positivity, SI dimensions, reversal palindromes, and Cholesky SPD metrics.</p>
      <p><a href="src/foliation_light_unification/claim_ledger.py"><code>claim_ledger.py</code></a> · <a href="tests/test_claim_ledger.py"><code>test_claim_ledger.py</code></a> · <a href="lean/FoliationVerification.lean"><code>FoliationVerification.lean</code></a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Self-Supervised Neural World Model</h3>
      <p>Compares <code>BaselineMLP</code>, <code>PINN</code>, <code>SymplecticHNN</code>, and <code>GeneralSelfSupervisedWorldModel</code> (zero hardcoded PDEs, O(1)-in-DOF JVP Coriolis) across 5-seed experiment arms and 10-DOF <code>FPUT10D</code>.</p>
      <p><a href="src/foliation_light_unification/general_world_model.py"><code>general_world_model.py</code></a> · <a href="experiments/run_experiment_arms.py"><code>run_experiment_arms.py</code></a> · <a href="experiments/run_10dof_benchmark.py"><code>run_10dof_benchmark.py</code></a></p>
    </td>
  </tr>
</table>

## What is proven vs assumed

All claims verified by [`verify_5d_sfed.py`](src/foliation_light_unification/verify_5d_sfed.py) and [`verify_11d_unification.py`](src/foliation_light_unification/verify_11d_unification.py) are registered in [`claim_ledger.py`](src/foliation_light_unification/claim_ledger.py) and enforced by [`tests/test_claim_ledger.py`](tests/test_claim_ledger.py):

| Claim ID | Statement Summary | Status | Evidence / Provenance |
| --- | --- | --- | --- |
| `sfed5d.dim.action_consistency` | 5D Maxwell field term carries SI action dimensions `M L^2 T^-1` | `formal` | `FoliationVerification.Dimensions.s5Field_eq_action` |
| `sfed5d.dim.interaction_consistency` | 5D brane interaction term carries SI action dimensions `M L^2 T^-1` | `formal` | `FoliationVerification.Dimensions.s5Int_eq_action` |
| `sfed5d.t1.dispersion_product` | Fixed-`w` null dispersion satisfies `(omega/k)*(d omega/dk) = u0^2` | `formal` | `FoliationVerification.Kinematics.phase_group_velocity_product` |
| `sfed5d.t1.tilted_foliation_speed_identity` | Tilted speed `u0 sec(psi) - uw tan(psi) = (u0 - uw sin(psi))/cos(psi)` exceeds `u0` iff `uw sin(psi) < u0 (1 - cos(psi))` | `formal` | `FoliationVerification.Kinematics.tilted_foliation_speed_gt_iff` |
| `sfed5d.t1.tilted_foliation_speed` | Tilted foliation `u0 sec(psi) - uw tan(psi)` matches `omega / k3` numerically | `derived` | `verify_5d_sfed.py::verify_theorem1_foliation_speed` |
| `sfed5d.t1.foliation_speed_hypothesis` | Vacuum light speed `c = u0` reflects relational foliation pace (`k_w = 0`) | `assumption` | `giovannetti2015quantum` |
| `sfed5d.t2.slice_interference` | Extended 5D double-slit modes produce interference and localized contrast on `w = w_b` | `derived` | `verify_5d_sfed.py::verify_theorem2_projection_interference` |
| `sfed5d.t2.no_photon_position_operator` | Massless photons lack a local 3D position operator; clicks need quantum detector coupling | `assumption` | `smith2007photon` |
| `sfed5d.t3.ew_kk_mass_bound` | Electroweak precision bounds lowest warped bulk gauge KK mass `m_KK >= 23 TeV/c^2` | `observational` | `davoudiasl2000bulk` |
| `sfed5d.t3.kk_dispersion_delay` | `R_eff(23 TeV) < 9e-21 m` and 60-digit exact vs Taylor delay agree to `< 1e-20` | `derived` | `verify_5d_sfed.py::verify_theorem3_dispersion_bounds` |
| `sfed5d.p4.cross_section_palindrome` | Sphere cross-section `A(lam) = pi(R^2 - lam^2)` reverses as a palindrome | `formal` | `FoliationVerification.CrossSection.sphereArea_palindrome` |
| `sfed5d.p4.thermodynamic_arrow_boundary` | Thermodynamic arrow depends on entropy boundary conditions, not foliation sign | `assumption` | `giovannetti2015quantum` |
| `sfed5d.t5.lhaaso_grb_bound` | LHAASO GRB 221009A bounds `E_QG,1 > 10 E_Pl`, `E_QG,2 > 6e-8 E_Pl` | `observational` | `cao2024stringent` |
| `sfed5d.t5.fermi_lat_grb_bound` | Fermi-LAT GRB 090510 bounds `E_QG,1 > 7.6 E_Pl` at ~31 GeV | `observational` | `vasileiou2013constraints` |
| `sfed5d.t5.magic_grb_bound` | MAGIC GRB 190114C bounds `E_QG,1 > 5.8e18 GeV`, `E_QG,2 > 6.3e10 GeV` | `observational` | `acciari2020bounds` |
| `sfed5d.t5.thick_brane_pw_bounds` | Thick-brane warp asymptotics, PW decoherence `Gamma_PW > 0`, `Lw < 2.69e-28 m` | `derived` | `verify_5d_sfed.py::verify_theorem5_thick_brane_and_pw` |
| `sfed5d.t6.rs_hierarchy_ansatz` | Randall–Sundrum warp ansatz `sigma(w) = k|w|` with `kL = 16 ln(10)` | `assumption` | `randall1999large` |
| `sfed5d.t6.electroweak_hierarchy_eval` | `M_IR = exp(-kL) M_Pl ~ 1.22 TeV`, `L_IR ~ 1.62e-19 m` | `derived` | `verify_5d_sfed.py::verify_theorem6_hierarchy_and_toe` |
| `sfed5d.t7.k7_isometry_and_gp_ansatz` | 11D `M_4 x K_7` (`CP^2 x S^2 x S^1`) yields 12 SM gauge isometries | `assumption` | `duff1994kaluza` |
| `sfed5d.t7.gp_fermion_localization` | Bulk fermion zero-mode overlaps yield exponential Yukawa hierarchy | `assumption` | `gherghetta2000bulk` |
| `sfed5d.t7.uv_scaling_and_gp_eval` | GP ratios, `[G_D]_UV = z - d_space = 0`, and `z=3` UV dispersion `< 1e-59` | `derived` | `verify_5d_sfed.py::verify_theorem7_unification_and_uv` |
| `sfed5d.t7.full_11d_toe_completion` | Complete UV-to-IR 11D unification yields full SM + IR gravity without tuning | `conjecture` | `sfed-5d-theory-formulation.md#theorem-7` |
| `unif11d.t1.sm_anomaly_cancellation` | Per-generation SM hypercharges over `Q` cancel all 4 local anomaly sums | `formal` | `FoliationVerification.Anomaly.anomaly_cancellation_n_generations` |
| `unif11d.t1.witten_su2_even` | Per-generation SM `SU(2)_L` doublet count equals 4 (even) | `formal` | `FoliationVerification.Anomaly.su2Doublets_sm_even` |
| `unif11d.t1.orbifold_cs_inflow` | 11D Chern–Simons inflow and twisted boundary states cancel orbifold tadpoles | `assumption` | `witten1996five` |
| `unif11d.t2.khronon_cs_positivity` | For `0 < alpha < 2`, `c_s^2 > 0 iff (lambda > 1 or lambda < 1/3)` | `formal` | `FoliationVerification.Khronon.cs_sq_pos_iff` |
| `unif11d.t2.khronon_cs_limit` | Along `alpha = kappa*(lambda-1)` (`kappa > 0`), `c_s^2 -> 1/kappa` as `lambda -> 1+` | `formal` | `FoliationVerification.Khronon.cs_sq_tendsto_inv_kappa` |
| `unif11d.t2.khronon_cs_general_positivity` | For `0 < alpha < 2` and `beta < 1`, general khronon `c_s^2(alpha, beta, lambda) > 0 iff (lambda > 1 or lambda < 1/3)` | `formal` | `FoliationVerification.Khronon.cs_sq_general_pos_iff` |
| `unif11d.t2.khronon_cherenkov_boundary` | At `beta = 0`, `0 < alpha < 2`, `lambda > 1`: `c_s^2 >= 1 iff alpha <= (lambda - 1)/(2*lambda - 1)` | `formal` | `FoliationVerification.Khronon.cs_sq_ge_one_iff_beta_zero` |
| `unif11d.t2.khronon_ppn_vanishing_locus` | Along `alpha = 2*beta`, both preferred-frame PPN parameters `alpha_1` and `alpha_2` vanish identically | `formal` | `FoliationVerification.Khronon.ppn_vanish_of_alpha_eq_two_beta` |
| `unif11d.t2.hl_rg_published_arms` | 1-loop projectable HL fixed points (`arXiv:2110.14688`) and IR `solve_ivp` arms | `derived` | [`experiments/hl_rg_arms_results.json`](experiments/hl_rg_arms_results.json) |
| `unif11d.t2.lorentz_recovery_rescue_arms` | Matter RG (`>= 10^34` e-folds), SUSY matter/khronon split, strong-coupling floor | `derived` | [`experiments/lorentz_recovery_arms_results.json`](experiments/lorentz_recovery_arms_results.json) |
| `unif11d.t2.khronon_pheno_bounds` | GW170817, solar PPN (`alpha_1`, `alpha_2`), BBN, Cherenkov (`c_s^2 in [1.0, 7.46e14]`) | `observational` | `blas2010consistent` |
| `unif11d.t2.ir_lorentz_recovery_conjecture` | IR Lorentz recovery `(lambda, beta, alpha) -> (1, 1, 0)` (refuted in 1-loop projectable HL; conditionally open under SUSY matter + non-projectable khronon) | `conjecture` | Open (`lorentz_recovery_arms_results.json`) |
| `unif11d.t3.sphere_piercing_chord` | Line at `b = R sin(alpha)` meets circle (`R > 0`) at 2 points, chord `2 R cos(alpha)` | `formal` | `FoliationVerification.Kinematics.chord_intersection` |
| `unif11d.t3.piercing_tunneling_delay` | Piercing delay equals `2 R cos(alpha)/u0 + L_w/u0` | `derived` | `verify_11d_unification.py::verify_theorem3_sphere_piercing` |
| `unif11d.t4.minkowski_lightcone` | For `c > 0`, `c^2 dt^2 - dx^2 = 0 iff |dx| = c|dt|` | `formal` | `FoliationVerification.Kinematics.minkowski_null_iff` |
| `unif11d.t4.minkowski_timelike` | For `c > 0`, `c^2 dt^2 - dx^2 > 0 iff |dx| < c|dt|` | `formal` | `FoliationVerification.Kinematics.minkowski_timelike_iff` |
| `unif11d.t4.shapiro_solar_and_lab` | Schwarzschild lapse modulation gives 1PN (`~118 us`) & 2PN (`~246 ps`) delays; `(Lw/r0)^2 < 1e-53` | `derived` | `verify_11d_unification.py::verify_theorem4_null_0d_and_shapiro` |
| `unif11d.t4.shapiro_picosecond_benchmark` | Solar grazing exact/2PN picosecond Shapiro GR benchmark | `observational` | `barco2025picosecond` |
| `unif11d.t4.ligo_rotor_feasibility` | Advanced LIGO-class meter-scale rotor interferometric feasibility bound | `observational` | `ballmer2010feasibility` |
| `unif11d.t5.gp_spatial_flatness` | For `r > r_s > 0`, Gullstrand–Painlevé slicing gives `g_rr^{GP} = -1` | `formal` | `FoliationVerification.Metric.gullstrand_painleve_g_rr_eq_neg_one` |
| `unif11d.t5.cholesky_spd_metric` | Lower-triangular `L` with positive diagonal implies `L * L^T` is positive definite | `formal` | `FoliationVerification.WorldModel.cholesky_metric_posDef` |
| `unif11d.t5.identifiability_chart_arms` | 5-chart, 5-seed empirical identifiability vs diffeomorphism/scale degeneracy | `derived` | [`experiments/identifiability_arms_results.json`](experiments/identifiability_arms_results.json) |
| `unif11d.t5.sota_5seed_experiment_arms` | 5-seed ablation arms across 5 physical systems (`sigma = 1e-2`) | `derived` | [`experiments/experiment_arms_5seed_results.json`](experiments/experiment_arms_5seed_results.json) |
| `unif11d.t5.fput10d_jvp_benchmark` | O(1)-in-DOF JVP Coriolis scaling and 10-DOF `FPUT10D` 3-seed benchmark | `derived` | [`experiments/benchmark_10dof_results.json`](experiments/benchmark_10dof_results.json) |
| `unif11d.t5.klein_gordon_10dof_benchmark` | 10-DOF (20D phase-space) 1+1D relativistic nonlinear Klein–Gordon (`phi^4`) lattice field 3-seed benchmark | `derived` | [`experiments/benchmark_klein_gordon_10dof_results.json`](experiments/benchmark_klein_gordon_10dof_results.json) |

## Lean 4 formal verification

Machine-checked proofs live under [`lean/`](lean/) using Mathlib and are built via [`lean.yml`](.github/workflows/lean.yml) with zero `sorry`, `axiom`, or `admit`:

- `FoliationVerification.Anomaly`: SM chiral anomaly cancellation over `ℚ` and even `SU(2)` doublet count.
- `FoliationVerification.Kinematics`: 2-point circle/sphere chord intersection (`2 R cos α`), Minkowski lightcone null/timelike biconditionals, `(ω/k)(dω/dk) = u₀²`, and tilted-foliation apparent speed identity/superluminal condition.
- `FoliationVerification.Metric`: Gullstrand–Painlevé spatial flatness `g_rr^{GP} = -1` for `r > r_s > 0`.
- `FoliationVerification.Khronon`: Non-projectable khronon `c_s² > 0 ↔ (λ > 1 ∨ λ < 1/3)` (both `β = 0` and general `β < 1`), exact Cherenkov boundary `c_s² ≥ 1 ↔ α ≤ (λ - 1)/(2λ - 1)`, `Filter.Tendsto` limit `1/κ` as `λ → 1⁺`, and PPN vanishing locus `α = 2β → α₁ = α₂ = 0`.
- `FoliationVerification.Dimensions`: SI exponent-vector arithmetic on `Fin 4 → ℤ` proving 5D Maxwell action term consistency.
- `FoliationVerification.CrossSection`: Proposition 4 reversal palindrome.
- `FoliationVerification.WorldModel`: `Matrix.PosDef` proof for Cholesky `L * Lᵀ` with positive diagonal.

```shell
cd lean && lake build
```

## RG flow and identifiability arm summaries

### 1-Loop Hořava–Lifshitz RG Flow & Lorentz-Recovery Arms (`status = derived`)

Evaluates published 1-loop projectable Hořava–Lifshitz β-functions ([`hl_rg_flow.py`](src/foliation_light_unification/hl_rg_flow.py), [`experiments/hl_rg_arms_results.json`](experiments/hl_rg_arms_results.json)) and Lorentz-recovery rescue mechanisms ([`lorentz_recovery_arms.py`](src/foliation_light_unification/lorentz_recovery_arms.py), [`experiments/lorentz_recovery_arms_results.json`](experiments/lorentz_recovery_arms_results.json)):

| Arm | Source / Method | Key Quantitative Finding | Verdict on IR `λ → 1` / Lorentz Recovery |
| --- | --- | --- | --- |
| `toy_power_law` | Baseline `b_lam = 0.25` | `eps_IR = 5.62e-7`, `c_s^2 = 0.500` (`alpha = 1.12e-6`) | **Refuted** as 1-loop HL (violates `|α_2| < 4e-7` & Cherenkov) |
| `projectable_3p1_published` | `arXiv:2110.14688` Eqs. 2.5–2.7, `solve_ivp` | Reproduces all 4 Table 1 + 8 Table 2 FPs; `max \|Δλ\| = 2.81e-3`; `λ > 1` hits pole | **Refuted** in 1-loop projectable HL (no finite FP reaches `λ = 1`) |
| `ir_lambda_stability` | `d(beta_lambda)/d(lambda)` over `72` grid points/side | Negative everywhere (`-1.33e5` to `-2.56e-3`); `1/(λ-1)` pole | **Refuted** (no smooth IR attractor at `λ = 1`) |
| `khronon_phenomenology` | `43,200` `(α, β, λ-1)` grid points | `20,868` direct-allowed (`16,584` w/ Cherenkov `c_s^2 >= 1` & `M_SC > 1 meV`), `100%` `c_s^2 > 0` (`[1.0, 7.46e14]`) | **Supports** positivity region; leaves `c_s^2` multi-decade wide |
| `projectable_2p1_published` | `arXiv:1706.06809` Eqs. 17–18 | Reproduces `(λ*, G*) = (15/14, 0)`; hits `G = 1.0` at `s = 57.03` | Non-perturbative blow-up |
| `emergent_lorentz_matter` | `arXiv:0906.3477` Eq. 5.28 | `51.5` e-folds (`M_Pl -> m_e`) suppresses `O(1)` `δc` to `0.468` (`α=0.1`); bounds need `>= 10^34` e-folds | **Refuted** as standalone matter mechanism |
| `susy_suppression` | `arXiv:hep-ph/0404271`, `arXiv:1109.4495` | `m_SUSY/M_* <= 1e-11` gives `δc <= 1e-22`; khronon SUSY breaks real time gauge (ghosts) | **Viable** for matter/gauge; **obstructed** for khronon gravity |
| `strong_coupling_scale` | `arXiv:0912.0550` Eqs. 21–22, 35–38 | `M_* <= sqrt(α) M_P` forces `α, \|λ-1\| >= (M_*/M_P)^2 > 0`; projectable `M_* <= 1.72e-13 eV` | **No-go** for perturbative `λ -> 1, α -> 0` |

### 5-Chart, 5-Seed Empirical Identifiability Study (`status = derived`)

Evaluates the unmodified [`world_model_discovery.py`](src/foliation_light_unification/world_model_discovery.py) learner across 5 paired coordinate/gauge charts over seeds `[11, 22, 33, 44, 55]` ([`identifiability_arms.py`](src/foliation_light_unification/identifiability_arms.py), [`experiments/identifiability_arms_results.json`](experiments/identifiability_arms_results.json)):

| Chart Arm | `p_ang` (`mean +/- std`) | Mapped `f(r)` Max Err (`mean +/- std`) | `E` Rel Std (`mean +/- std`) | Raw `-w_1` | Orbit |
| --- | --- | --- | --- | --- | --- |
| `areal_r` | `2.0000 +/- 7.76e-16` | `8.66e-16 +/- 6.45e-16` | `9.93e-17 +/- 3.24e-17` | `1.0000` | `PASS` |
| `isotropic` | `1.8901 +/- 9.55e-03` | `2.39e-04 +/- 4.12e-05` | `1.62e-06 +/- 7.58e-07` | `0.9932` | `PASS` |
| `gullstrand_painleve` | `2.0000 +/- 7.76e-16` | `1.40e-01 +/- 1.29e-02` | `7.23e-04 +/- 2.55e-04` | `2.8382` | `BIAS` |
| `smooth_diffeo` (`a=0.02`) | `1.7188 +/- 1.49e-02` | `1.19e-02 +/- 2.08e-04` | `1.09e-05 +/- 4.29e-06` | `1.0783` | `PASS` |
| `global_scale` (`c=3.5`) | `2.0000 +/- 7.94e-16` | `3.33e-15 +/- 2.76e-15` | `1.36e-16 +/- 2.91e-17` | `3.5000` | `PASS` |

- **Identifiable:** `p_ang = 2.0` across areal-`r`-preserving charts (`areal_r`, `gullstrand_painleve`, `global_scale`); mapped dimensionless lapse `f(r)` across zero-shift charts; pulled-back Killing energy and angular momentum conserved (`< 1e-12` relative std) across all 5 charts.
- **Degenerate / Non-covariant:** Absolute `r_s` vs global scale `c` (`raw -w_1 = 3.5000 = c * r_s`); individual `(w_1, w_2)` weights under nonlinear radial diffeomorphisms; fixed monomial `r_chart^p * phi_dot` under nonlinear maps (`isotropic`, `smooth_diffeo`); zero-shift ansatz `f_theta(r) * t_dot` fails in `gullstrand_painleve` due to shift `g_tr = -sqrt(r_s/r)`.

## Neural world-model benchmark

All four PyTorch models are trained on weak-field curved-brane null trajectories (`r_0 in [4, 8] r_s`) and evaluated **out-of-distribution** in the strong-curvature regime (`r_0 in [2.2, 3.8] r_s`). Full JSON metrics live in [`experiments/benchmark_results.json`](experiments/benchmark_results.json).

| Model | Hardcoded PDEs | OOD MSE (`sigma = 0`) | Energy Drift (`sigma = 0`) | OOD MSE (`sigma = 1e-2`) | Energy Drift (`sigma = 1e-2`) | Metric MAE (`sigma = 0`) |
| --- | --- | --- | --- | --- | --- | --- |
| `BaselineMLP` | No | `1.28e-04` | `3.11e-02` | `9.79e-05` | `3.77e-02` | `n/a` |
| `PINN` | Yes | `1.29e-04` | `2.80e-02` | `6.48e-05` | `3.16e-02` | `n/a` |
| `SymplecticHNN` | No (Hamiltonian prior) | `3.91e-04` | `1.39e-02` | `4.44e-04` | **`1.37e-02`** | `n/a` |
| `SelfSupervisedWorldModel` | No (invariant loss) | **`3.19e-06`** | **`2.17e-03`** | **`1.95e-05`** | `1.48e-02` | `1.96e-03` |

### 5-System 5-Seed Experiment Arms (`sigma = 1e-2`, RTX 5070)

[`general_world_model.py`](src/foliation_light_unification/general_world_model.py) generalizes to arbitrary `dof` via Cholesky SPD metrics (`torch.linalg.solve`), removes the `1/r` ansatz, and was evaluated across 5 physical systems and 5 seeds (`[11, 22, 33, 44, 55]`, `120` epochs, full JSON in [`experiments/experiment_arms_5seed_results.json`](experiments/experiment_arms_5seed_results.json)):

| System (`dof`) | Model / Arm | OOD MSE (`mean +/- std`) | Energy Drift (`mean +/- std`) |
| --- | --- | --- | --- |
| Schwarzschild (`2`) | `BaselineMLP` | `1.11e-03 +/- 4.59e-04` | `3.11e-02 +/- 1.12e-02` |
| Schwarzschild (`2`) | `PINN` | `1.11e-03 +/- 4.61e-04` | `3.12e-02 +/- 1.15e-02` |
| Schwarzschild (`2`) | `SymplecticHNN` | **`8.18e-04 +/- 2.57e-04`** | `2.75e-02 +/- 6.14e-03` |
| Schwarzschild (`2`) | `SSWM_baseline` | `9.91e-04 +/- 1.69e-04` | **`2.52e-02 +/- 4.33e-03`** |
| Schwarzschild (`2`) | `SSWM_denoiser_t0` | `9.33e-04 +/- 1.96e-04` | `2.52e-02 +/- 4.39e-03` |
| Schwarzschild (`2`) | `SSWM_cap_denoiser` | `1.12e-03 +/- 2.61e-04` | `2.92e-02 +/- 6.19e-03` |
| Kerr (`a=0.7M`, `2`) | `BaselineMLP` | `1.62e-03 +/- 4.54e-04` | `2.04e-02 +/- 7.00e-03` |
| Kerr (`a=0.7M`, `2`) | `PINN` | `1.60e-03 +/- 4.45e-04` | `2.03e-02 +/- 7.01e-03` |
| Kerr (`a=0.7M`, `2`) | `SymplecticHNN` | **`1.51e-03 +/- 2.41e-04`** | `1.45e-02 +/- 5.34e-03` |
| Kerr (`a=0.7M`, `2`) | `SSWM_baseline` | `1.72e-03 +/- 2.57e-04` | `1.33e-02 +/- 2.37e-03` |
| Kerr (`a=0.7M`, `2`) | `SSWM_denoiser_t0` | `1.67e-03 +/- 2.50e-04` | **`1.33e-02 +/- 2.37e-03`** |
| Kerr (`a=0.7M`, `2`) | `SSWM_cap_denoiser_occ` | `1.73e-03 +/- 1.86e-04` | `1.38e-02 +/- 5.06e-03` |
| ThickBrane5D (`2`) | `BaselineMLP` | `3.23e-02 +/- 1.08e-02` | `6.42e-02 +/- 9.91e-03` |
| ThickBrane5D (`2`) | `PINN` | `3.22e-02 +/- 1.10e-02` | `6.42e-02 +/- 9.88e-03` |
| ThickBrane5D (`2`) | `SymplecticHNN` | `7.78e-02 +/- 5.85e-02` | `8.52e-02 +/- 4.45e-02` |
| ThickBrane5D (`2`) | `SSWM_baseline` | `7.80e-03 +/- 3.49e-03` | `4.71e-02 +/- 1.71e-02` |
| ThickBrane5D (`2`) | `SSWM_cap_denoiser` | `6.39e-03 +/- 4.58e-03` | `4.89e-02 +/- 2.67e-02` |
| ThickBrane5D (`2`) | `SSWM_cap_denoiser_occ` | **`5.39e-03 +/- 4.04e-03`** | **`4.09e-02 +/- 2.55e-02`** |
| DoublePendulum (`2`) | `BaselineMLP` | **`1.72e-01 +/- 2.69e-02`** | `2.06e-01 +/- 1.40e-02` |
| DoublePendulum (`2`) | `PINN` | `1.72e-01 +/- 2.69e-02` | `2.06e-01 +/- 1.40e-02` |
| DoublePendulum (`2`) | `SymplecticHNN` | `6.59e-01 +/- 2.35e-01` | `2.05e-01 +/- 1.55e-02` |
| DoublePendulum (`2`) | `SSWM_baseline` | `5.66e-01 +/- 2.64e-01` | `2.15e-01 +/- 5.53e-02` |
| DoublePendulum (`2`) | `SSWM_cap_denoiser` | `2.10e-01 +/- 1.11e-01` | **`1.11e-01 +/- 4.77e-02`** |
| DoublePendulum (`2`) | `SSWM_cap_denoiser_occ` | `2.21e-01 +/- 1.10e-01` | `1.17e-01 +/- 3.99e-02` |
| Orbital5D_3DOF (`3`) | `BaselineMLP` | `1.51e-02 +/- 7.48e-03` | `1.77e-01 +/- 7.26e-02` |
| Orbital5D_3DOF (`3`) | `PINN` | `1.57e-02 +/- 7.33e-03` | `1.83e-01 +/- 7.08e-02` |
| Orbital5D_3DOF (`3`) | `SymplecticHNN` | `2.98e-02 +/- 1.42e-02` | `1.20e-01 +/- 4.26e-02` |
| Orbital5D_3DOF (`3`) | `SSWM_baseline` | `8.03e-03 +/- 2.88e-03` | `1.37e-01 +/- 2.65e-02` |
| Orbital5D_3DOF (`3`) | `SSWM_cap_denoiser` | **`4.19e-03 +/- 1.48e-03`** | **`6.33e-02 +/- 2.04e-02`** |
| Orbital5D_3DOF (`3`) | `SSWM_cap_denoiser_occ` | `6.46e-03 +/- 4.44e-03` | `6.99e-02 +/- 2.46e-02` |

*(See [`experiments/experiment_arms_5seed_results.json`](experiments/experiment_arms_5seed_results.json) for all 8 arms including `SSWM_capacity_res`.)*

### 10-DOF `FPUT10D` Benchmark & O(1) JVP Scaling (`sigma = 1e-2`, RTX 5070)

Using O(1)-in-DOF double-backward JVP Coriolis computation (`dof=2`: `1.23x`, `dof=3`: `1.49x`, `dof=10`: `3.31x` speedup, `54.31 -> 16.41 ms`), evaluated across 3 seeds (`[11, 22, 33]`, `120` epochs, full JSON in [`experiments/benchmark_10dof_results.json`](experiments/benchmark_10dof_results.json)):

| Model | OOD MSE (`mean +/- std`) | Energy Drift (`mean +/- std`) |
| --- | --- | --- |
| `BaselineMLP` | **`2.90e-02 +/- 1.11e-02`** | `1.76e-01 +/- 1.46e-02` |
| `PINN` | `2.90e-02 +/- 1.11e-02` | `1.76e-01 +/- 1.46e-02` |
| `SymplecticHNN` | `7.69e-02 +/- 2.21e-02` | **`1.51e-01 +/- 3.87e-02`** |
| `SSWM_baseline` | `6.27e-02 +/- 1.78e-02` | `1.85e-01 +/- 4.36e-02` |
| `SSWM_cap_denoiser` | `3.64e-02 +/- 1.74e-02` | `1.63e-01 +/- 2.88e-02` |
| `SSWM_cap_denoiser_occ` | `5.61e-02 +/- 1.45e-02` | `1.70e-01 +/- 3.90e-02` |

`SSWM_cap_denoiser` cuts OOD MSE by 42% vs `SSWM_baseline` (`3.64e-02` vs `6.27e-02`) and 53% vs `SymplecticHNN` (`7.69e-02`), while `BaselineMLP`/`PINN` remain lower in OOD MSE (`2.90e-02`).

### 10-DOF `KleinGordon10D` Relativistic Lattice Field Benchmark (`sigma = 1e-2`, RTX 5070)

10-site periodic 1+1D relativistic nonlinear Klein–Gordon (`phi^4`) lattice PDE (`phi_tt - c^2 phi_xx + m^2 phi + g phi^3 = 0`, 20D phase space, `c = 1.0`, `m = 0.8`, `g = 1.0`), evaluated across 3 seeds (`[11, 22, 33]`, `120` epochs, full JSON in [`experiments/benchmark_klein_gordon_10dof_results.json`](experiments/benchmark_klein_gordon_10dof_results.json)):

| Model | OOD MSE (`mean +/- std`) | Energy Drift (`mean +/- std`) |
| --- | --- | --- |
| `BaselineMLP` | **`1.92e-02 +/- 6.07e-03`** | `1.05e-01 +/- 1.30e-02` |
| `PINN` | `1.92e-02 +/- 6.07e-03` | `1.05e-01 +/- 1.30e-02` |
| `SymplecticHNN` | `8.70e-02 +/- 1.51e-02` | `1.51e-01 +/- 1.33e-02` |
| `SSWM_baseline` | `6.47e-02 +/- 1.96e-02` | `1.29e-01 +/- 9.64e-03` |
| `SSWM_cap_denoiser` | `2.61e-02 +/- 3.48e-03` | **`8.42e-02 +/- 1.62e-02`** |
| `SSWM_cap_denoiser_occ` | `4.59e-02 +/- 8.78e-03` | `9.73e-02 +/- 3.49e-02` |

`SSWM_cap_denoiser` achieves the lowest relativistic Hamiltonian energy drift (**`8.42e-02`** vs `1.05e-01` for `BaselineMLP`/`PINN` and `1.51e-01` for `SymplecticHNN`) while cutting OOD MSE by 60% vs `SSWM_baseline` (`2.61e-02` vs `6.47e-02`) and 70% vs `SymplecticHNN` (`8.70e-02`).

## Quick start

Managed with [uv](https://docs.astral.sh/uv/) and Python `>= 3.12`.

```shell
# 1. Install dependencies and git hooks
uv sync
uv run pre-commit install

# 2. Run all theorem checks, claim ledger output, and discovery demo
PYTHONPATH=src uv run python src/foliation_light_unification/main.py

# 3. Build Lean 4 formal proofs and verify the claim ledger
cd lean && lake build && cd ..
uv run pytest tests/test_claim_ledger.py

# 4. Run benchmarks and full quality suite
uv run python experiments/run_experiment_arms.py
uv run python experiments/run_10dof_benchmark.py
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check
```

## Architecture and pipeline

Analytical theorem checks, Lean 4 formal proofs, experiment arms, and PyTorch world-model benchmarks feed the canonical manuscripts published in [`mujakayadan/papers`](https://github.com/mujakayadan/papers).

```mermaid
flowchart LR
  A[Lean 4 Proofs & Claim Ledger] --> B[verify_5d_sfed.py / verify_11d_unification.py]
  C[RG, Identifiability & PyTorch Arms] --> B
  B --> D[foliation-light-5d-sfed]
  C --> E[foliation-unification-11d]
  D --> F[mujakayadan/papers]
  E --> F
  F -->|repository_dispatch: paper-updated| G[blog]
```

## Repository layout

```text
foliation-light-unification/
├── .agents/skills/
│   ├── manage-dependencies/SKILL.md        # uv dependency management skill
│   ├── verify-claims/SKILL.md              # Lean 4 + claim ledger verification skill
│   └── verify-python/SKILL.md              # Python format/lint/type/test skill
├── .github/workflows/
│   ├── ci.yml                              # Lint, typecheck, and pytest on PRs and main
│   └── lean.yml                            # Lean 4 + Mathlib CI build
├── docs/theory/
│   ├── sfed-5d-literature-audit.md         # 5D-SFED literature audit and guardrails
│   ├── sfed-5d-theory-formulation.md       # 5D-SFED theorem statements and proofs
│   ├── unification-11d-literature-audit.md # 11D unification literature audit
│   └── unification-11d-theory-formulation.md # 11D orbifold, Shapiro, and discovery notes
├── experiments/
│   ├── run_benchmark.py                    # 4-way PyTorch OOD and noise benchmark runner
│   ├── benchmark_results.json              # Recorded metrics across sigma in {0, 1e-3, 1e-2}
│   ├── run_sota_benchmark.py               # 5-system 5-seed coordinate-free SOTA runner
│   ├── benchmark_sota_results.json         # 5-system 5-seed mean/std results
│   ├── run_gpu_scaling.py                  # GPU scaling benchmark runner
│   ├── benchmark_gpu_results.json          # Recorded GPU scaling benchmark results
│   ├── run_experiment_arms.py              # 5-seed experiment-arms ablation runner
│   ├── experiment_arms_results.json        # 2-seed ablation results
│   ├── experiment_arms_5seed_results.json  # 5-seed 8-arm benchmark results
│   ├── run_10dof_benchmark.py              # 10-DOF FPUT10D & JVP scaling runner
│   ├── benchmark_10dof_results.json        # 10-DOF FPUT10D 3-seed results
│   ├── run_klein_gordon_10dof.py           # 10-DOF 1+1D nonlinear Klein-Gordon runner
│   ├── benchmark_klein_gordon_10dof_results.json # 10-DOF KleinGordon10D 3-seed results
│   ├── run_hl_rg_arms.py                   # Hořava–Lifshitz 1-loop RG flow arms runner
│   ├── hl_rg_arms_results.json             # Published fixed points & IR flow results
│   ├── run_lorentz_recovery_arms.py        # Lorentz-recovery rescue arms runner
│   ├── lorentz_recovery_arms_results.json  # Matter RG, SUSY, and strong-coupling results
│   ├── run_identifiability_arms.py         # 5-chart, 5-seed identifiability runner
│   └── identifiability_arms_results.json   # Multi-chart identifiability & gauge results
├── lean/
│   ├── lakefile.toml                       # Lean 4 package & Mathlib configuration
│   ├── lean-toolchain                      # Pinned Lean 4 toolchain version
│   ├── lake-manifest.json                  # Pinned Mathlib manifest
│   ├── FoliationVerification.lean          # Root Lean module importing all proof modules
│   └── FoliationVerification/              # Formal Anomaly, Kinematics, Metric, Khronon, Dim, WorldModel proofs
├── src/foliation_light_unification/
│   ├── main.py                             # CLI entrypoint running verifications + discovery
│   ├── claim_ledger.py                     # 5-status machine-checked claim ledger
│   ├── hl_rg_flow.py                       # 1-loop projectable HL RG flow & khronon bounds
│   ├── lorentz_recovery_arms.py            # Emergent matter RG, SUSY & strong-coupling arms
│   ├── identifiability_arms.py             # 5-chart coordinate/gauge identifiability arms
│   ├── general_world_model.py              # GeneralSelfSupervisedWorldModel (O(1) JVP, SPD)
│   ├── neural_world_model.py               # BaselineMLP, PINN, SymplecticHNN, SelfSupervisedWorldModel
│   ├── verify_5d_sfed.py                   # 5D-SFED dimensional, GRB, and hierarchy checks
│   ├── verify_11d_unification.py           # 11D anomaly, RG, piercing, Shapiro & identifiability checks
│   └── world_model_discovery.py            # Pure-Python self-supervised invariant discovery demo
└── tests/
    ├── test_claim_ledger.py                # Enforces Lean theorems, zero-sorry, and derived paths
    ├── test_general_world_model.py         # d-DOF JVP, BPTT, and SPD Cholesky tests
    ├── test_hl_rg_flow.py                  # HL RG fixed-point validation & trajectory tests
    ├── test_identifiability_arms.py        # Multi-chart identifiability arm tests
    ├── test_lorentz_recovery_arms.py       # Lorentz-recovery rescue arm tests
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
