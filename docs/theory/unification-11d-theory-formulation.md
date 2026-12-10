# Theoretical Formulation: 11D Foliation-Preserving Unification, Curved-Brane Piercing Kinematics, and Self-Supervised Theory Discovery

**Author:** `@theorist`
**Verification Scripts:** `src/foliation_light_unification/verify_11d_unification.py` and `src/foliation_light_unification/world_model_discovery.py` (all 5 theorem suites + self-supervised discovery passing)
**Literature Basis:** `docs/theory/unification-11d-literature-audit.md` and `refs.bib`

---

## 1. Overview & Motivation

The 5D Static Foliation Electrodynamics (5D-SFED) formulation established its 11D $\mathrm{Diff}_{\mathcal{F}}$ unification lift on $\mathcal{M}_{11} = \mathcal{M}_4 \times K_7 / \mathbb{Z}_2$ (`duff1994kaluza`, `gherghetta2000bulk`, `wang2017gravity`). The 11D unification study resolves three deeper dynamical, geometric, and epistemic questions:
1. **Quantum & RG Consistency (Theorems 1–2):** Does chiral fermion localization on $K_7/\mathbb{Z}_2$ cancel all local gauge/gravitational anomalies (`witten1996five`, `faux1999intersecting`), and does 1-loop Hořava–Lifshitz RG flow (`barvinsky2016renormalization`, `blas2010consistent`) drive $c_{\mathrm{eff}}(\mu) \to u^0$ in the IR?
2. **Curved-Brane Piercing & Gravitational Time Delay (Theorems 3–4):** What happens when a static higher-dimensional light ray pierces a *curved* 2-sphere/3-brane (two intersections and tunneling delay), why does a photon have "0D" null proper time ($ds^2 = 0 \implies d\tau = 0$) while massive worldtubes remain causally bounded, and how does differential staticness (varying lapse $N(\mathbf{x})$) reproduce exact Schwarzschild Shapiro time delays (`barco2025picosecond`, `ballmer2010feasibility`)?
3. **Self-Supervised Theory Discovery vs. PINNs (Theorem 5):** Can a self-supervised neural physics engine (`cranmer2020lagrangian`, `liu2021machine`, `liu2022machine`, `zhan2024learning`) discover curved-brane conservation laws and optical slowdown $n_{\mathrm{eff}}(r)$ *without* hardcoded PDE residuals, and what are its fundamental identifiability limits?

---

## 2. Theorems and Proofs

### Theorem 1: Orbifold Anomaly Cancellation on $K_7 / \mathbb{Z}_2$

**Statement:**
Consider 11D foliation-preserving unification on $\mathcal{M}_{11} = \mathcal{M}_4 \times K_7 / \mathbb{Z}_2$ with $K_7 = \mathbb{CP}^2 \times S^2 \times S^1$ (`duff1994kaluza`) and Gherghetta–Pomarol bulk fermion localization (`gherghetta2000bulk`). Quantum consistency on the 4D orbifold fixed planes $\mathcal{M}_4^{(i)}$ ($w = 0, L$) requires:
1. **Local Anomaly Inflow & Tadpole Matching (`witten1996five`, `faux1999intersecting`):**
   The 11D Chern–Simons action $S_{\mathrm{CS}} \propto \int_{\mathcal{M}_{11}} C_3 \wedge G_4 \wedge G_4$ induces an anomaly inflow across the orbifold boundaries that cancels the 4D fixed-plane anomaly 6-form $I_6^{(i)}$ if and only if:
   $$d I_{11}^{\mathrm{CS}} + \sum_{i} \delta(w - w_i)\, I_6^{(i)} = 0,$$
   requiring twisted-sector / M5-brane-like boundary states when bulk modes alone leave a nonzero tadpole.
2. **Exact Algebraic 4D Chiral Cancellation:**
   For each Standard Model generation of left-handed Weyl fermions $\{Q_L(3,2,+\tfrac{1}{6}),\, u_R^c(\bar{3},1,-\tfrac{2}{3}),\, d_R^c(\bar{3},1,+\tfrac{1}{3}),\, L_L(1,2,-\tfrac{1}{2}),\, e_R^c(1,1,+1)\}$ surviving the $\mathbb{Z}_2$ projection, all five local and global anomaly coefficients vanish identically:
   $$\sum_f n_c n_w Y_f = 0 \quad (\mathrm{U}(1)_Y\text{--}\mathrm{grav}^2), \qquad \sum_f n_c n_w Y_f^3 = 0 \quad (\mathrm{U}(1)_Y^3),$$
   $$\sum_{\mathrm{SU}(2)\text{ dbl}} n_c \tfrac{1}{2} Y_f = 0 \quad (\mathrm{SU}(2)_L^2 \mathrm{U}(1)_Y), \qquad \sum_{\mathrm{SU}(3)\text{ trip}} n_w \tfrac{1}{2} Y_f = 0 \quad (\mathrm{SU}(3)_C^2 \mathrm{U}(1)_Y),$$
   and $N_{\mathrm{doublets}} = 3 + 1 = 4 \equiv 0 \pmod 2$ (Witten $\mathrm{SU}(2)_L$ global anomaly cancellation).

**Proof:**
Under a gauge/diffeomorphism variation $\delta_\Lambda$ on $\mathcal{M}_{11}$ with $\mathbb{Z}_2$ fixed planes at $w = w_i$, the Bianchi identity $dG_4 = \sum_i \delta(w - w_i) X_4^{(i)}$ modifies $\delta_\Lambda S_{\mathrm{CS}}$ by boundary terms proportional to $\int_{\mathcal{M}_4^{(i)}} I_4^{1,(i)}$ (`witten1996five`, `faux1999intersecting`), which cancel the 1-loop chiral fermion anomalies $I_6^{(i)}$ via descent when the tadpole condition holds. Evaluating the four trace sums over $\{Q_L, u_R^c, d_R^c, L_L, e_R^c\}$ gives $0$ identically (verified to machine precision in `verify_11d_unification.py`), and $N_{\mathrm{doublets}} = 4$ is even. $\blacksquare$

---

### Theorem 2: 1-Loop Anisotropic RG Flow of $\mathrm{Diff}_{\mathcal{F}}$ Gravity & Lorentz-Recovery Scope

**Statement:**
In the 3+1D IR effective action of non-projectable Hořava–Lifshitz gravity (`blas2010consistent`, `wang2017gravity`, `barvinsky2016renormalization`) invariant under $\mathrm{Diff}_{\mathcal{F}}$:
$$S_{\mathrm{HL}} = \frac{1}{16\pi G_{\mathrm{HL}}} \int dt\, d^3x\, N\sqrt{g} \left( K_{ij}K^{ij} - \lambda K^2 + \beta R - \alpha a_i a^i + \sum_{s=2}^{3} \kappa_s \mathcal{O}_{2s}(\nabla, R_{ij}, a_i) \right),$$
where $a_i = \partial_i \ln N$ and $\beta(\mu) \equiv c_{\mathrm{eff}}^2(\mu) / u_0^2$:
1. **Formal Khronon Positivity (`FoliationVerification.Khronon`):** For $0 < \alpha < 2$, the khronon scalar sound speed $c_s^2 = \frac{2-\alpha}{\alpha}\frac{\lambda-1}{3\lambda-1}$ satisfies $c_s^2 > 0 \iff (\lambda > 1 \lor \lambda < 1/3)$, and along $\alpha = \kappa(\lambda - 1)$ ($\kappa > 0$), $\lim_{\lambda \to 1^+} c_s^2 = 1/\kappa$.
2. **1-Loop Projectable RG Flow (`hl_rg_flow.py`, `experiments/hl_rg_arms_results.json`):** Reproducing the published 1-loop (3+1)D projectable HL $\beta$-functions (`arXiv:2110.14688`) and (2+1)D $\beta$-functions (`arXiv:1706.06809`) shows that all 4 finite-$\lambda$ UV fixed points sit at $\lambda < 1/3$, never flow to $\lambda = 1$ in the IR, and $\beta_\lambda$ exhibits a $1/(\lambda - 1)$ pole with $\partial\beta_\lambda/\partial\lambda < 0$ around $\lambda = 1$ (refuting naive toy power-law IR attraction).
3. **Phenomenological & Rescue-Arm Constraints (`lorentz_recovery_arms.py`):** Over $43{,}200$ $(\alpha, \beta, \lambda - 1)$ grid points subject to GW170817, solar-system PPN ($\alpha_1, \alpha_2$), BBN, Cherenkov ($c_s^2 \ge 1$), and $M_{\mathrm{SC}} > 1\text{ meV}$ bounds, $16{,}584$ points are viable with $c_s^2 \in [1.0, 7.46 \times 10^{14}]$. Standalone matter RG requires $\ge 10^{34}$ e-folds (`arXiv:0906.3477`), whereas SUSY protects matter ($m_{\mathrm{SUSY}}/M_* \le 10^{-11}$) without directly supersymmetrizing the khronon (`arXiv:1109.4495`) and strong coupling $M_* \le \sqrt{\alpha} M_{\mathrm{Pl}}$ (`arXiv:0912.0550`) prevents perturbative $\lambda \to 1, \alpha \to 0$ recovery. Thus IR Lorentz recovery $(\lambda, \beta, \alpha) \to (1, 1, 0)$ remains an **open conjecture** (`unif11d.t2.ir_lorentz_recovery_conjecture`).

**Evidence Summary:**
The khronon positivity region and $\lambda \to 1^+$ limit are machine-checked in Lean 4 (`FoliationVerification.Khronon.cs_sq_pos_iff`, `cs_sq_tendsto_inv_kappa`); the 1-loop fixed points, `solve_ivp` trajectories, PPN/Cherenkov scans, and matter/SUSY/strong-coupling bounds are evaluated in `hl_rg_flow.py` and `lorentz_recovery_arms.py` and checked by `verify_11d_unification.py`. $\blacksquare$

---

### Theorem 3: Curved-Sphere Piercing & Tunneling Delay

**Statement:**
Consider a static 5D/11D null ray $\mathcal{W}$ piercing a curved 2-sphere (or 3-brane) $\mathcal{S}_R$ of radius $R$ and finite thick-brane width $L_w$ at impact parameter $b = R\sin\alpha$ ($\alpha \in [0, \pi/2)$), traversed by a foliation advancing at $u^0 = c_0$. In contrast to a flat-plane cut (which yields a single instantaneous intersection):
1. **Topological Double Intersection:** For $0 \le \alpha < \pi/2$, $\mathcal{W} \cap \mathcal{S}_R$ consists of **two** distinct topological intersections (entry and exit) separated by chord length $d(\alpha) = 2R\cos\alpha$ (coalescing to a single grazing point at $\alpha = \pi/2$).
2. **Piercing & Tunneling Delay:** The total foliation traversal delay between entry and exit is:
   $$\Delta t_{\mathrm{pierce}}(R) = \frac{2R\cos\alpha}{u^0} + \Delta t_{\mathrm{tunnel}}(L_w),$$
   where $\Delta t_{\mathrm{tunnel}}(L_w) \sim L_w / u^0$ is the thick-brane crossing/tunneling contribution (bounded by LHAASO to $\Delta t_{\mathrm{tunnel}} \lesssim L_w / c_0 \approx 8.97 \times 10^{-37}\text{ s}$ for $L_w \lesssim 2.69 \times 10^{-28}\text{ m}$).

**Proof:**
In coordinates centered on $\mathcal{S}_R$ ($x^2 + y^2 = R^2$), a ray at $y = b = R\sin\alpha$ intersects $\mathcal{S}_R$ at $x_{\pm} = \pm \sqrt{R^2 - b^2} = \pm R\cos\alpha$, giving two real solutions for $\alpha < \pi/2$ and chord $x_+ - x_- = 2R\cos\alpha$. Dividing by the foliation traversal rate $u^0$ and adding the finite thick-brane width traversal $\Delta t_{\mathrm{tunnel}}(L_w)$ yields $\Delta t_{\mathrm{pierce}}(R)$ (verified in `verify_11d_unification.py`). $\blacksquare$

---

### Theorem 4: 0D Null-Proper-Time Projection & Differential-Drift Shapiro Delay

**Statement:**
1. **0D Null Proper Time vs. 1D Causal Worldtube:** Along any 4D/5D null ray ($ds^2 = 0$), the proper-time interval vanishes identically ($d\tau = \sqrt{ds^2}/c_0 = 0$): from its own intrinsic frame, a photon accumulates zero proper time ("0D" / zero age between emission and absorption). By contrast, any massive observer/detector traces a timelike 1D worldtube ($ds^2 > 0$, $v < c_0$) whose endpoints remain strictly causally bounded within the lightcone.
2. **Differential Staticness & Shapiro Time Delay (`barco2025picosecond`, `ballmer2010feasibility`):** On a curved Schwarzschild brane with spatially varying foliation lapse $N(r) = \sqrt{1 - r_s/r}$ ($r_s = 2GM/c_0^2$), differential proper-time pacing $d\tau = N(r)\,dt$ induces an effective coordinate light speed:
   $$c_{\mathrm{eff}}(r) = \frac{dr}{dt}\Big|_{\mathrm{radial}} = c_0 \left(1 - \frac{r_s}{r}\right) = c_0 N^2(r).$$
   Integrating along a grazing null ray from $r_E$ to $r_R$ with closest approach $r_0$ reproduces the exact Schwarzschild Shapiro time delay, whose 1PN and 2PN/exact-GR terms are:
   $$\Delta t_{\mathrm{STD}}^{(1\mathrm{PN})} = \frac{2GM}{c_0^3}\ln\!\left(\frac{4 r_E r_R}{r_0^2}\right), \qquad \Delta t_{\mathrm{STD}}^{(2\mathrm{PN})} \sim \frac{15\pi}{8}\frac{r_s^2}{c_0 r_0},$$
   matching solar grazing picosecond-level GR corrections (`barco2025picosecond`) and satisfying meter-scale LIGO-rotor interferometric bounds (`ballmer2010feasibility`) with thick-brane correction $(L_w/r_0)^2 \lesssim 7.24 \times 10^{-54}$.

**Proof:**
Setting $ds^2 = c_0^2 N^2(r) dt^2 - N^{-2}(r) dr^2 - r^2 d\Omega^2 = 0$ for radial propagation ($d\Omega = 0$) gives $dr/dt = c_0 N^2(r) = c_0(1 - r_s/r)$, while $ds^2 = 0$ implies $d\tau = 0$. For $r_E = r_R = 1\text{ AU}$ and $r_0 = R_\odot$, $\Delta t_{\mathrm{STD}}^{(1\mathrm{PN})} = 1.195 \times 10^{-4}\text{ s}$ (one-way) and $\Delta t_{\mathrm{STD}}^{(2\mathrm{PN})} = 2.463 \times 10^{-10}\text{ s}$ ($\sim 246\text{ ps}$, `barco2025picosecond`). At $r_0 = 0.1\text{ m}$ (`ballmer2010feasibility`), $(L_w/r_0)^2 = (2.69\times 10^{-28}/0.1)^2 = 7.24\times 10^{-54} \ll 1$ (verified in `verify_11d_unification.py`). $\blacksquare$

---

### Theorem 5: Identifiability & Gauge-Equivalence of Self-Supervised World Models

**Statement:**
Contrast Physics-Informed Neural Networks (PINNs), which minimize a *hardcoded* PDE residual $\|\mathcal{D}_{\mathrm{known}}[u_\theta]\|^2$, with a **Self-Supervised Neural Physics Engine** combining Lagrangian Neural Networks (`cranmer2020lagrangian`), conservation-law discovery (`liu2021machine`, `zhan2024learning`), and invertible symmetry flows (`liu2022machine`):
1. **Autonomous Discovery:** Given only raw curved-brane trajectory states $(r, \phi, \dot{r}, \dot{\phi}, \dot{t})$ with *zero* hardcoded metric or geodesic equations, minimizing intra-trajectory variance of candidate invariants $\mathcal{I}_\theta(q, \dot{q})$ uniquely recovers:
   - The angular momentum exponent $p = 2.000000$ ($L_z = r^2\dot{\phi}$, relative std $1.23 \times 10^{-16}$);
   - The optical slowdown factor $f_\theta(r) = c_{\mathrm{eff}}(r)/c_0 = 1 - r_s/r$ ($w_1 = -1.000000$, $w_2 = 0.000000$, Killing energy $E_\theta = f_\theta(r)\dot{t}$ relative std $1.14 \times 10^{-16}$);
   - The Gullstrand–Painlevé invertible coordinate flow (`liu2022machine`) rendering the spatial slice flat ($g_{rr}^{\mathrm{GP}} = -1$).
2. **Fundamental Identifiability Limit:** Purely observational trajectory discovery is invariant under (i) global radial/temporal rescaling $(r, r_s) \mapsto (\kappa r, \kappa r_s)$ and (ii) coordinate diffeomorphisms $q \mapsto \tilde{q}(q)$ preserving Euler–Lagrange stationarity. Consequently, fixing absolute scale, UV unitarity, and causal lightcone structure requires explicit physical priors (e.g., asymptotic $c_0$, unitarity, and $\mathrm{Diff}_{\mathcal{F}}$ causality) for out-of-distribution generalization.

**Evidence Summary:**
Eliminating the unknown trajectory-specific constants $\ln L_z$ and $E_\infty$ by mean-centering $\ln\dot{\phi} + p\ln r$ and differencing $f_\theta(r_i)\dot{t}_i - f_\theta(r_0)\dot{t}_0 = 0$ yields a convex linear least-squares problem whose unique global minimum recovers $p = 2$ and $f_\theta(r) = 1 - r_s/r$ in the areal chart (`world_model_discovery.py`). The Gullstrand–Painlevé spatial flatness identity $g_{rr}^{\mathrm{GP}} = -1$ and Cholesky positive-definiteness $L L^T \succ 0$ are formally proven in Lean 4 (`FoliationVerification.Metric.gullstrand_painleve_g_rr_eq_neg_one`, `FoliationVerification.WorldModel.cholesky_metric_posDef`). Empirical 5-seed multi-chart identifiability (`areal_r`, `isotropic`, `gullstrand_painleve`, `smooth_diffeo`, `global_scale`) is evaluated in `identifiability_arms.py` (`experiments/identifiability_arms_results.json`), confirming covariant pullback conservation (`< 1e-12` relative std), global-scale degeneracy (`raw -w_1 = c r_s`), and shift-induced bias in `gullstrand_painleve` (`f_err = 1.40e-1`). $\blacksquare$

---

## 3. Claim Ledger & Verification (`claim_ledger.py`)

All mathematical, empirical, assumed, observational, and open claims across `verify_5d_sfed.py` and `verify_11d_unification.py` are tracked in `src/foliation_light_unification/claim_ledger.py` and verified by `tests/test_claim_ledger.py` and `tests/test_theory_verifications.py`.
