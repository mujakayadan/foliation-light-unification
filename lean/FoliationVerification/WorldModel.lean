import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Cholesky Metric Positive-Definiteness (`WorldModel.lean`)

Formalizes the structural guarantee used in the self-supervised world model's
learned metric parameterization `M(q) = L(q) L(q)ᵀ`: any real `n × n`
lower-triangular matrix `L` with strictly positive diagonal entries produces a
strictly positive-definite metric matrix `L * Lᵀ`.
-/

namespace FoliationVerification.WorldModel

open Matrix

/-- If `L` is a real lower-triangular matrix indexed by a finite linear order `ι`
with strictly positive diagonal entries, then `L * Lᵀ` is positive definite. -/
theorem lowerTriangular_mul_transpose_posDef {ι : Type*} [Fintype ι] [DecidableEq ι]
    [LinearOrder ι] (L : Matrix ι ι ℝ) (hL : L.IsLowerTriangular)
    (hdiag : ∀ i : ι, 0 < L i i) :
    (L * Lᵀ).PosDef := by
  have hdet : L.det ≠ 0 := hL.det_ne_zero_iff.mpr fun i => (hdiag i).ne'
  have hunit : IsUnit L := L.isUnit_iff_isUnit_det.mpr (Ne.isUnit hdet)
  have hinj : Function.Injective L.vecMul := Matrix.vecMul_injective_iff_isUnit.mpr hunit
  have hpd : (L * Lᴴ).PosDef := Matrix.PosDef.mul_conjTranspose_self L hinj
  have hct : Lᴴ = Lᵀ := by
    ext i j
    simp
  rwa [hct] at hpd

/-- Specialization of `lowerTriangular_mul_transpose_posDef` to `n × n` real
matrices `Matrix (Fin n) (Fin n) ℝ` (Cholesky metric factor of dimension `n`). -/
theorem cholesky_metric_posDef {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ)
    (hL : L.IsLowerTriangular) (hdiag : ∀ i : Fin n, 0 < L i i) :
    (L * Lᵀ).PosDef :=
  lowerTriangular_mul_transpose_posDef L hL hdiag

end FoliationVerification.WorldModel
