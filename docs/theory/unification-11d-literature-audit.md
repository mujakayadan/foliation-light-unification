# 11D Foliation-Preserving Unification Literature Audit Report

**Project:** 11D Foliation-Preserving Unification, Curved-Brane Shapiro Delay, and Self-Supervised Neural Physics Engines
**Bibliography File:** `refs.bib` (34 verified entries: 26 5D-SFED baseline + 8 new 11D unification entries)
**Audit Scope:** Maps the 8 new 11D unification entries alongside the 26-entry 5D-SFED baseline to the three 11D unification pillars:
- **(A) 11D Orbifold Anomaly Cancellation & 1-Loop Hořava–Lifshitz RG Flow**
- **(B) Curved-Brane Piercing, Shapiro Time Delay, & Differential Staticness**
- **(C) Self-Supervised Neural Physics Engines (contrasted with Physics-Informed Neural Networks / PINNs)**

---

## 1. New 11D Unification Entries: Quick-Reference Mapping Table

| Cite Key | Year | DOI / arXiv ID | Pillar | Role |
| :--- | :--- | :--- | :--- | :--- |
| `witten1996five` | 1996 | `10.1016/0550-3213(96)00032-6` | (A) | Foundational / Constrains |
| `faux1999intersecting` | 1999 | `10.1016/s0550-3213(99)00294-1` | (A) | Strongly Constrains / Formalizes |
| `barco2025picosecond` | 2025 | `10.1088/1402-4896/ae08f9` | (B) | Supports / Benchmarks |
| `ballmer2010feasibility` | 2010 | `10.1088/0264-9381/27/18/185018` | (B) | Supports / Experimental Bound |
| `cranmer2020lagrangian` | 2020 | `10.48550/arxiv.2003.04630` | (C) | Supports / Formalizes |
| `liu2021machine` | 2021 | `10.1103/physrevlett.126.180604` | (C) | Supports / Formalizes |
| `liu2022machine` | 2022 | `10.1103/physrevlett.128.180201` | (C) | Supports / Formalizes |
| `zhan2024learning` | 2024 | `10.1103/prxquantum.5.010350` | (C) | Supports / Quantum Extension |

---

## 2. Detailed Audit of the 8 New 11D Unification Entries

### Theme (A): 11D Orbifold Anomaly Cancellation & 1-Loop Hořava–Lifshitz RG Flow

1. **`witten1996five`** — Witten, E. (1996). *Five-branes and M-theory on an orbifold*. Nuclear Physics B, 463(2–3), 383–397. DOI: `10.1016/0550-3213(96)00032-6` (arXiv:hep-th/9512219).
   - **Core Result:** Establishes the duality between Type IIB superstring theory on K3 and 11D M-theory compactified on the orbifold $(S^1)^5/\mathbb{Z}_2$, demonstrating that non-perturbative M5-branes wrapped on internal cycles naturally emerge at orbifold fixed points to supply required physical degrees of freedom and cancel anomalies.
   - **Relation to 11D Unification (Theme A):** Provides the foundational 11D orbifold mechanism for the $\mathcal{M}_4 \times K_7/\mathbb{Z}_2$ compactification. **Constrains** naive $\mathbb{Z}_2$ orbifold projections: truncating bulk modes on an orbifold fixed plane is not free—twisted-sector / brane-localized states (analogous to M5-branes) are dynamically required for quantum consistency.

2. **`faux1999intersecting`** — Faux, M., Lüst, D., & Ovrut, B. A. (1999). *Intersecting orbifold planes and local anomaly cancellation in M-theory*. Nuclear Physics B, 554, 437–483. DOI: `10.1016/s0550-3213(99)00294-1` (arXiv:hep-th/9903028).
   - **Core Result:** Develops a systematic local anomaly-cancellation formalism for 11D M-theory on orbifolds with intersecting fixed planes, proving that local gauge and gravitational anomaly matching on lower-dimensional intersections forces specific twisted multiplets (vector, tensor, or hypermultiplets) to reside on the orbifold sub-manifolds—even on odd-dimensional planes that would otherwise carry no bulk anomaly.
   - **Relation to 11D Unification (Theme A):** **Crucial consistency guardrail.** For $\mathcal{M}_4 \times K_7/\mathbb{Z}_2$ with chiral fermions localized via Gherghetta–Pomarol bulk profiles (`gherghetta2000bulk`), local cubic/mixed gauge and gravitational anomalies on the 4D orbifold fixed planes must cancel via Chern–Simons inflow and twisted brane matter (`faux1999intersecting`), directly constraining the allowed fermion/gauge content alongside 1-loop Hořava–Lifshitz RG flow (`barvinsky2016renormalization`).

---

### Theme (B): Curved-Brane Piercing, Shapiro Time Delay, & Differential Staticness

3. **`barco2025picosecond`** — Barco, Ó. del (2025). *Picosecond-level corrections to the Shapiro time delay in a Schwarzschild spacetime*. Physica Scripta. DOI: `10.1088/1402-4896/ae08f9` (arXiv:2509.11366).
   - **Core Result:** Derives an exact analytical expression for the Shapiro time delay (STD) in Schwarzschild spacetime and compares it against first-order Schwarzschild (1Sch), second-order Schwarzschild (2Sch), and first-order post-Newtonian (1PN) approximations, finding picosecond- to sub-picosecond-level discrepancies for solar grazing rays.
   - **Relation to 11D Unification (Theme B):** Establishes the precision GR benchmark for curved-brane null piercing. When a static higher-dimensional light sheet pierces a curved 3+1D Schwarzschild brane foliation $\Sigma_t$ (differential staticness: varying lapse $N(\mathbf{x}) = \sqrt{1 - r_s/r}$ shifts local foliation traversal rate), the resulting coordinate arrival delay must reproduce the exact Schwarzschild Shapiro time delay and respect picosecond-level 2PN/exact-GR corrections (`barco2025picosecond`).

4. **`ballmer2010feasibility`** — Ballmer, S. W., Márka, S., & Shawhan, P. S. (2010). *Feasibility of measuring the Shapiro time delay over meter-scale distances*. Classical and Quantum Gravity, 27(18), 185018. DOI: `10.1088/0264-9381/27/18/185018` (arXiv:0905.1823).
   - **Core Result:** Demonstrates that Advanced LIGO-class kilometer-scale laser interferometers have sufficient optical phase sensitivity to detect laboratory/meter-scale Shapiro time delays ($\Delta t_{\mathrm{STD}}$) generated by a rapidly rotating massive composite rotor placed near the beam path, achieving $\mathrm{SNR} \sim 8$ over one year of integration.
   - **Relation to 11D Unification (Theme B):** Bridges cosmological/solar-system Shapiro tests to tabletop/interferometric laboratory bounds. Provides a concrete experimental benchmark for testing whether curved-brane differential staticness (foliation lapse modulation $N(\mathbf{x})$) introduces any anomalous $\mathcal{O}(L_w^2/r^2)$ or KK-mediated correction to the meter-scale Shapiro delay.

---

### Theme (C): Self-Supervised Neural Physics Engines (Contrasted with PINNs)

5. **`cranmer2020lagrangian`** — Cranmer, M., Greydanus, S., Hoyer, S., Battaglia, P., Spergel, D. N., & Ho, S. (2020). *Lagrangian Neural Networks*. arXiv preprint. DOI: `10.48550/arxiv.2003.04630`.
   - **Core Result:** Introduces Lagrangian Neural Networks (LNNs), which parameterize an arbitrary scalar Lagrangian $\mathcal{L}_\theta(q, \dot{q})$ and enforce the Euler–Lagrange equations via automatic differentiation rather than imposing a fixed PDE residual (as in standard PINNs) or requiring canonical momenta (as in HNNs). Successfully learns relativistic particle dynamics and continuous 1D wave equations directly from trajectory data while preserving energy conservation.
   - **Relation to 11D Unification (Theme C):** Provides the core variational architecture for the self-supervised neural physics engine: instead of hardcoding a known PDE loss (PINNs), an LNN-style architecture discovers the effective 4D/5D Lagrangian directly from observed null/foliation trajectories and enforces Euler–Lagrange stationarity.

6. **`liu2021machine`** — Liu, Z., & Tegmark, M. (2021). *Machine Learning Conservation Laws from Trajectories* (AI Poincaré). Physical Review Letters, 126, 180604. DOI: `10.1103/physrevlett.126.180604` (arXiv:2011.04698).
   - **Core Result:** Presents AI Poincaré, a self-supervised algorithm that discovers functionally independent conserved quantities (energy, angular momentum, hidden invariants) directly from raw trajectory data without prior knowledge of the governing differential equations, using prewhitening, neural autoencoding, local tangent-space dimension estimation, and symbolic regression.
   - **Relation to 11D Unification (Theme C):** Enables autonomous verification of foliation-induced conserved quantities (e.g., Killing invariants, $E_\infty$, angular momentum, and 5D null norm $g_{AB} k^A k^B = 0$) from simulated or observed brane-piercing trajectories without supervising on the analytical metric.

7. **`liu2022machine`** — Liu, Z., & Tegmark, M. (2022). *Machine Learning Hidden Symmetries*. Physical Review Letters, 128, 180201. DOI: `10.1103/physrevlett.128.180201` (arXiv:2109.09721).
   - **Core Result:** Formulates symmetry discovery as PDE-residual minimization over invertible neural networks (normalizing flows), learning coordinate transformations that reveal hidden symmetries obscured in raw coordinates—notably rediscovering the Gullstrand–Painlevé coordinates for the Schwarzschild black hole metric.
   - **Relation to 11D Unification (Theme C):** **Direct conceptual bridge between Theme (B) and Theme (C).** Just as Liu & Tegmark's invertible neural flow maps Schwarzschild coordinates to Gullstrand–Painlevé (flat-spatial-slice) foliation coordinates, a self-supervised invertible flow can learn the foliation map $\Phi_t: \Sigma_t \hookrightarrow \mathcal{M}_5$ that renders curved-brane Shapiro dynamics maximally symmetric / static in the higher-dimensional bulk.

8. **`zhan2024learning`** — Zhan, Y., Elben, A., Huang, H.-Y., & Tong, Y. (2024). *Learning Conservation Laws in Unknown Quantum Dynamics*. PRX Quantum, 5, 010350. DOI: `10.1103/prxquantum.5.010350` (arXiv:2309.00774).
   - **Core Result:** Develops a sample-efficient algorithm with rigorous theoretical guarantees to learn local and global conservation laws in unknown closed and open quantum many-body dynamics using classical shadows, SVD, and robust polynomial interpolation (demonstrated on $\mathbb{Z}_2$ lattice gauge theories and MBL spin chains).
   - **Relation to 11D Unification (Theme C):** Extends classical self-supervised conservation-law discovery (`liu2021machine`) to the quantum regime—essential for learning Page–Wootters clock-system invariants ($\hat{H}_{\mathrm{tot}}|\Psi\rangle = 0$) and quantum-optical photon-number / coherence conservation laws without assuming classical trajectories.

---

## 3. 5D-SFED Baseline (26 Verified Entries in `refs.bib`)

All 26 baseline entries from the 5D-SFED study remain in `refs.bib` and anchor the 11D unification extensions:
- **5D Kaluza–Klein, Space–Time–Matter, & Warped Branes:** `overduin1997kaluza` (`10.1016/s0370-1573(96)00046-4`), `billyard2001induced` (`10.1023/a:1013046825852`), `wesson2009consequences` (`10.48550/arxiv.0905.0113`), `rasouli2022noncompactified` (`10.3390/universe8080431`), `baptista2025test` (`10.1088/1361-6382/ad9b67`), `randall1999large` (`10.1103/physrevlett.83.3370`), `choudhury2007generalization` (`10.1103/physrevd.76.064030`), `duff1994kaluza` (`10.48550/arxiv.hep-th/9410046`), `gherghetta2000bulk` (`10.1016/s0550-3213(00)00392-8`).
- **KK & Astrophysical Lorentz-Invariance Bounds:** `davoudiasl2000bulk` (`10.1016/s0370-2693(99)01430-6`), `jaeckel2014hidden` (`10.48550/arxiv.1408.0019`), `vasileiou2013constraints` (`10.1103/physrevd.87.122001`), `cao2024stringent` (`10.1103/physrevlett.133.071501`), `acciari2020bounds` (`10.1103/physrevlett.125.021301`).
- **Hořava–Lifshitz UV Gravity & Renormalization:** `wang2017gravity` (`10.1142/s0218271817300142`), `blas2010consistent` (`10.1103/physrevlett.104.181302`), `barvinsky2016renormalization` (`10.1103/physrevd.93.064022`).
- **Emergent Time, Problem of Time, & Two-Time Physics:** `giovannetti2015quantum` (`10.1103/physrevd.92.045033`), `foti2021time` (`10.1038/s41467-021-21782-4`), `diaz2025parallel` (`10.1103/wpnf-4nnn`), `anderson2014problem` (`10.1111/nyas.12510`), `frederico2010transition` (`10.1103/physrevd.82.021701`), `bars2014local` (`10.1103/physrevd.89.043515`).
- **Geometric Wave–Particle Duality & Photon Localization:** `dolce2012classical` (`10.1016/j.aop.2012.06.001`), `smith2007photon` (`10.1088/1367-2630/9/11/414`), `sanz2010understanding` (`10.1016/j.aop.2009.12.005`).

---

## 4. Synthesis & Guardrails for `@theorist` (11D Unification)

1. **Theme (A) — Anomaly Cancellation & 1-Loop RG:** Any 11D $\mathcal{M}_4 \times K_7/\mathbb{Z}_2$ chiral orbifold (`duff1994kaluza`, `gherghetta2000bulk`) must satisfy local anomaly cancellation on fixed planes (`witten1996five`, `faux1999intersecting`), requiring anomaly-free chiral generation spectra and Chern–Simons inflow, while 1-loop Hořava–Lifshitz RG flow (`barvinsky2016renormalization`, `blas2010consistent`) governs the running of the foliation coupling $\lambda(\mu)$ and UV-to-IR Lorentz recovery ($c_{\mathrm{eff}} \to c_0$).
2. **Theme (B) — Curved-Brane Shapiro Delay:** When the static higher-dimensional light sheet intersects a curved 3+1D Schwarzschild brane with spatially varying lapse $N(\mathbf{x}) = \sqrt{1 - r_s/r}$, the apparent 3D coordinate speed $c_{\mathrm{coord}}(\mathbf{x}) = N^2(\mathbf{x}) c_0$ (isotropic/Schwarzschild radial) must reproduce the exact Shapiro time delay (`barco2025picosecond`) and stay within meter-scale interferometric bounds (`ballmer2010feasibility`).
3. **Theme (C) — Self-Supervised Neural Physics vs. PINNs:** Unlike PINNs (which require hardcoding the target PDE residual), the neural physics engine should combine Lagrangian variational structure (`cranmer2020lagrangian`), conservation-law discovery (`liu2021machine`, `zhan2024learning`), and invertible coordinate-flow symmetry learning (`liu2022machine`) to recover the static bulk metric and foliation map $\Phi_t$ directly from curved-brane trajectory data.
