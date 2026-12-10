import Mathlib.Tactic

/-!
# SI Dimensional Analysis of 5D Electrodynamics (`Dimensions.lean`)

Mirrors the `Dim` SI exponent-vector model `(M, L, T, Q)` from `verify_5d_sfed.py`
on `Fin 4 → ℤ` and proves that both the 5D Maxwell field term and the 5D brane
current interaction term carry exact action dimensions `M L² T⁻¹`.
-/

namespace FoliationVerification.Dimensions

/-- SI dimensional exponent vector over `(M, L, T, Q)` represented on `Fin 4 → ℤ`. -/
abbrev Dim := Fin 4 → ℤ

/-- Multiplication of dimensional exponent vectors corresponds to exponent addition. -/
def dimMul (a b : Dim) : Dim := fun i => a i + b i

/-- Division of dimensional exponent vectors corresponds to exponent subtraction. -/
def dimDiv (a b : Dim) : Dim := fun i => a i - b i

/-- Integer power of a dimensional exponent vector corresponds to scalar multiplication. -/
def dimPow (a : Dim) (n : ℤ) : Dim := fun i => n * a i

/-- Fundamental SI base dimensions: mass `M`, length `L`, time `T`, charge `Q`. -/
def dimM : Dim := ![1, 0, 0, 0]
def dimL : Dim := ![0, 1, 0, 0]
def dimT : Dim := ![0, 0, 1, 0]
def dimQ : Dim := ![0, 0, 0, 1]

/-- Action dimension `M L² T⁻¹` (`J · s`). -/
def dimAction : Dim := dimMul dimM (dimMul (dimPow dimL 2) (dimPow dimT (-1)))

/-- Velocity dimension `L T⁻¹` (`m / s`). -/
def dimVelocity : Dim := dimMul dimL (dimPow dimT (-1))

/-- Force dimension `M L T⁻²` (`N`). -/
def dimForce : Dim := dimMul dimM (dimMul dimL (dimPow dimT (-2)))

/-- Magnetic field dimension `M T⁻¹ Q⁻¹` (`T`). -/
def dimBField : Dim := dimDiv dimForce (dimMul dimQ dimVelocity)

/-- Electric field dimension `M L T⁻² Q⁻¹` (`V / m`). -/
def dimEField : Dim := dimDiv dimForce dimQ

/-- Electromagnetic 5-potential dimension `[A_A] = [B] L = M L T⁻¹ Q⁻¹`. -/
def dimAPotential : Dim := dimMul dimBField dimL

/-- Electromagnetic field strength tensor dimension `[F_{AB}] = [A] / L`. -/
def dimFTensor : Dim := dimDiv dimAPotential dimL

/-- Vacuum permeability dimension `[μ₀] = M L Q⁻²`. -/
def dimMu0 : Dim := dimMul dimM (dimMul dimL (dimPow dimQ (-2)))

/-- 5D magnetic permeability dimension `[μ₅] = [μ₀] L = M L² Q⁻²`. -/
def dimMu5 : Dim := dimMul dimMu0 dimL

/-- 5D spacetime volume element dimension `[d⁵X] = L⁵`. -/
def dimD5x : Dim := dimPow dimL 5

/-- 5D Maxwell Lagrangian density dimension `[F_{AB} F^{AB} / μ₅]`. -/
def dimMaxwellLagrangian : Dim := dimDiv (dimPow dimFTensor 2) dimMu5

/-- 5D Maxwell field action dimension `[(d⁵X / c₀) * (F² / μ₅)]`. -/
def dimS5Field : Dim := dimMul (dimDiv dimD5x dimVelocity) dimMaxwellLagrangian

/-- 4D current density dimension `[j^μ] = Q T⁻¹ L⁻²`. -/
def dimJ4 : Dim := dimMul dimQ (dimMul (dimPow dimT (-1)) (dimPow dimL (-2)))

/-- Dirac delta brane localization dimension `[δ(w - w_b)] = L⁻¹`. -/
def dimDeltaW : Dim := dimPow dimL (-1)

/-- 5D brane current density dimension `[J^A_brane] = [j^μ] [δ(w)]`. -/
def dimJ5Brane : Dim := dimMul dimJ4 dimDeltaW

/-- 5D brane interaction action dimension `[(d⁵X / c₀) * A_A J^A_brane]`. -/
def dimS5Int : Dim := dimMul (dimDiv dimD5x dimVelocity) (dimMul dimAPotential dimJ5Brane)

/-- Dimensional multiplication is commutative. -/
theorem dimMul_comm (a b : Dim) : dimMul a b = dimMul b a := by
  ext i
  simp [dimMul, add_comm]

/-- Dimensional multiplication is associative. -/
theorem dimMul_assoc (a b c : Dim) : dimMul (dimMul a b) c = dimMul a (dimMul b c) := by
  ext i
  simp [dimMul, add_assoc]

/-- Dividing any dimension vector by itself gives dimensionless exponents. -/
theorem dimDiv_self (a : Dim) : dimDiv a a = fun _ => 0 := by
  ext i
  simp [dimDiv]

/-- Exponent addition law for dimensional powers. -/
theorem dimPow_add (a : Dim) (m n : ℤ) :
    dimMul (dimPow a m) (dimPow a n) = dimPow a (m + n) := by
  ext i
  simp [dimMul, dimPow, add_mul]

/-- `[E] / [c] = [B]`, matching `F_{0i} = -E_i / c₀` and `F_{ij} = B_k`. -/
theorem eField_div_velocity_eq_bField : dimDiv dimEField dimVelocity = dimBField := by
  ext i
  fin_cases i <;> simp [dimDiv, dimMul, dimPow, dimEField, dimBField, dimForce, dimVelocity,
    dimM, dimL, dimT, dimQ] <;> norm_num

/-- `[F_{AB}] = [B]`. -/
theorem fTensor_eq_bField : dimFTensor = dimBField := by
  ext i
  fin_cases i <;> simp [dimFTensor, dimAPotential, dimDiv, dimMul, dimPow, dimBField, dimForce,
    dimVelocity, dimM, dimL, dimT, dimQ] <;> norm_num

/-- The 5D Maxwell field term `(d⁵X / c₀) F_{AB} F^{AB} / μ₅` has action dimensions. -/
theorem s5Field_eq_action : dimS5Field = dimAction := by
  ext i
  fin_cases i <;> simp [dimS5Field, dimD5x, dimVelocity, dimMaxwellLagrangian, dimFTensor,
    dimAPotential, dimBField, dimForce, dimMu5, dimMu0, dimAction, dimDiv, dimMul, dimPow,
    dimM, dimL, dimT, dimQ] <;> norm_num

/-- The 5D brane current interaction `(d⁵X / c₀) A_A J^A_brane` has action dimensions. -/
theorem s5Int_eq_action : dimS5Int = dimAction := by
  ext i
  fin_cases i <;> simp [dimS5Int, dimD5x, dimVelocity, dimAPotential, dimBField, dimForce,
    dimJ5Brane, dimJ4, dimDeltaW, dimAction, dimDiv, dimMul, dimPow, dimM, dimL, dimT, dimQ] <;>
    norm_num

end FoliationVerification.Dimensions
