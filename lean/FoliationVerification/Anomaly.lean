import Mathlib.Tactic

/-!
# Standard Model Chiral Anomaly Cancellation (`Anomaly.lean`)

Formalizes exact algebraic cancellation of all four local gauge and mixed
gravitational anomaly sums over `ℚ` for each Standard Model Weyl fermion
generation, together with Witten `SU(2)_L` global anomaly parity (`4` doublets,
which is even).
-/

namespace FoliationVerification.Anomaly

/-- A chiral left-handed Weyl fermion multiplet under `SU(3)_C × SU(2)_L × U(1)_Y`. -/
structure SMWeylMultiplet where
  /-- Dimension of the `SU(3)_C` color representation (`3` or `1`). -/
  nc : ℕ
  /-- Dimension of the `SU(2)_L` weak representation (`2` or `1`). -/
  nw : ℕ
  /-- Weak hypercharge `Y ∈ ℚ`. -/
  y : ℚ
  deriving DecidableEq, Repr

/-- One generation of left-handed Standard Model Weyl fermions:
`Q_L(3, 2, 1/6)`, `u_R^c(3̄, 1, -2/3)`, `d_R^c(3̄, 1, 1/3)`,
`L_L(1, 2, -1/2)`, and `e_R^c(1, 1, 1)`. -/
def smGeneration : List SMWeylMultiplet :=
  [ ⟨3, 2, 1 / 6⟩
  , ⟨3, 1, -2 / 3⟩
  , ⟨3, 1, 1 / 3⟩
  , ⟨1, 2, -1 / 2⟩
  , ⟨1, 1, 1⟩ ]

/-- Mixed `U(1)_Y - grav²` anomaly coefficient `∑ nc * nw * Y`. -/
def gravAnomaly (gen : List SMWeylMultiplet) : ℚ :=
  (gen.map fun m => (m.nc : ℚ) * (m.nw : ℚ) * m.y).sum

/-- Cubic `U(1)_Y³` anomaly coefficient `∑ nc * nw * Y³`. -/
def u1CubedAnomaly (gen : List SMWeylMultiplet) : ℚ :=
  (gen.map fun m => (m.nc : ℚ) * (m.nw : ℚ) * m.y ^ 3).sum

/-- Mixed `SU(2)_L² - U(1)_Y` anomaly coefficient `∑_{nw=2} nc * (1/2) * Y`. -/
def su2U1Anomaly (gen : List SMWeylMultiplet) : ℚ :=
  (gen.map fun m => if m.nw = 2 then (m.nc : ℚ) * (1 / 2 : ℚ) * m.y else 0).sum

/-- Mixed `SU(3)_C² - U(1)_Y` anomaly coefficient `∑_{nc=3} nw * (1/2) * Y`. -/
def su3U1Anomaly (gen : List SMWeylMultiplet) : ℚ :=
  (gen.map fun m => if m.nc = 3 then (m.nw : ℚ) * (1 / 2 : ℚ) * m.y else 0).sum

/-- Total number of `SU(2)_L` left-handed doublets per generation. -/
def su2DoubletCount (gen : List SMWeylMultiplet) : ℕ :=
  (gen.map fun m => if m.nw = 2 then m.nc else 0).sum

/-- The mixed gravitational `U(1)_Y - grav²` anomaly vanishes for a Standard Model generation. -/
theorem gravAnomaly_sm_eq_zero : gravAnomaly smGeneration = 0 := by
  simp only [gravAnomaly, smGeneration, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  norm_num

/-- The cubic `U(1)_Y³` anomaly vanishes for a Standard Model generation. -/
theorem u1CubedAnomaly_sm_eq_zero : u1CubedAnomaly smGeneration = 0 := by
  simp only [u1CubedAnomaly, smGeneration, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  norm_num

/-- The mixed `SU(2)_L² - U(1)_Y` anomaly vanishes for a Standard Model generation. -/
theorem su2U1Anomaly_sm_eq_zero : su2U1Anomaly smGeneration = 0 := by
  simp only [su2U1Anomaly, smGeneration, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  norm_num

/-- The mixed `SU(3)_C² - U(1)_Y` anomaly vanishes for a Standard Model generation. -/
theorem su3U1Anomaly_sm_eq_zero : su3U1Anomaly smGeneration = 0 := by
  simp only [su3U1Anomaly, smGeneration, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  norm_num

/-- Each Standard Model generation has exactly 4 `SU(2)_L` doublets. -/
theorem su2DoubletCount_sm_eq_four : su2DoubletCount smGeneration = 4 := by
  simp only [su2DoubletCount, smGeneration, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  decide

/-- The number of `SU(2)_L` doublets per generation is even (Witten anomaly-free). -/
theorem su2Doublets_sm_even : Even (su2DoubletCount smGeneration) := by
  rw [su2DoubletCount_sm_eq_four]
  exact ⟨2, rfl⟩

/-- All four local anomaly sums vanish and `SU(2)_L` doublets remain even for any `nGen`
generations of Standard Model fermions. -/
theorem anomaly_cancellation_n_generations (nGen : ℕ) :
    (nGen : ℚ) * gravAnomaly smGeneration = 0 ∧
    (nGen : ℚ) * u1CubedAnomaly smGeneration = 0 ∧
    (nGen : ℚ) * su2U1Anomaly smGeneration = 0 ∧
    (nGen : ℚ) * su3U1Anomaly smGeneration = 0 ∧
    Even (nGen * su2DoubletCount smGeneration) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [gravAnomaly_sm_eq_zero]
  · simp [u1CubedAnomaly_sm_eq_zero]
  · simp [su2U1Anomaly_sm_eq_zero]
  · simp [su3U1Anomaly_sm_eq_zero]
  · exact su2Doublets_sm_even.mul_left nGen

/-- For any rational quark-doublet hypercharge `yQ : ℚ`, the Standard Model charge-ratio
family `(yQ, -4*yQ, 2*yQ, -3*yQ, 6*yQ)` cancels all four local anomaly sums identically. -/
theorem parametric_anomaly_cancellation (yQ : ℚ) :
    let gen : List SMWeylMultiplet :=
      [⟨3, 2, yQ⟩, ⟨3, 1, -4 * yQ⟩, ⟨3, 1, 2 * yQ⟩, ⟨1, 2, -3 * yQ⟩, ⟨1, 1, 6 * yQ⟩]
    gravAnomaly gen = 0 ∧
    u1CubedAnomaly gen = 0 ∧
    su2U1Anomaly gen = 0 ∧
    su3U1Anomaly gen = 0 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
  · simp only [gravAnomaly, u1CubedAnomaly, su2U1Anomaly, su3U1Anomaly,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    ring

end FoliationVerification.Anomaly
