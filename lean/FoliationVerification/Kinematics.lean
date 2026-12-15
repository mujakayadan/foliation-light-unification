import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# Curved-Brane Piercing, Minkowski Lightcones, and Dispersion (`Kinematics.lean`)

Formalizes three foundational kinematic identities:
1. Curved-sphere chord intersection: a ray at impact parameter `b = R sin α`
   (`α ∈ [0, π/2)`, `R > 0`) meets the circle `x² + y² = R²` at exactly two
   distinct points separated by chord length `2 R cos α`.
2. Minkowski null and timelike interval equivalence: for `c > 0`,
   `c² dt² - dx² = 0 ↔ |dx| = c |dt|` and `c² dt² - dx² > 0 ↔ |dx| < c |dt|`.
3. Kaluza–Klein / 5D null dispersion relation: `ω² = u₀² (k² + k_w²)` with
   `k > 0` and `u₀ > 0` implies `v_ph * v_gr = (ω / k) * (dω / dk) = u₀²`.
-/

namespace FoliationVerification.Kinematics

/-- A line `y = R sin α` with `R > 0` and `α ∈ [0, π/2)` intersects the circle
`x² + y² = R²` at exactly two distinct points `∓ R cos α` separated by `2 R cos α`. -/
theorem chord_intersection {R α : ℝ} (hR : 0 < R) (hα0 : 0 ≤ α) (hα1 : α < Real.pi / 2) :
    let b := R * Real.sin α
    let xEntry := -(R * Real.cos α)
    let xExit := R * Real.cos α
    xEntry ^ 2 + b ^ 2 = R ^ 2 ∧
    xExit ^ 2 + b ^ 2 = R ^ 2 ∧
    xEntry < xExit ∧
    (∀ x : ℝ, x ^ 2 + b ^ 2 = R ^ 2 → x = xEntry ∨ x = xExit) ∧
    xExit - xEntry = 2 * R * Real.cos α := by
  have hcos : 0 < Real.cos α :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], hα1⟩
  have hcirc : (R * Real.cos α) ^ 2 + (R * Real.sin α) ^ 2 = R ^ 2 := by
    calc
      (R * Real.cos α) ^ 2 + (R * Real.sin α) ^ 2
          = R ^ 2 * (Real.sin α ^ 2 + Real.cos α ^ 2) := by ring
      _ = R ^ 2 * 1 := by rw [Real.sin_sq_add_cos_sq]
      _ = R ^ 2 := by ring
  refine ⟨?_, hcirc, ?_, ?_, ?_⟩
  · calc
      (-(R * Real.cos α)) ^ 2 + (R * Real.sin α) ^ 2
          = (R * Real.cos α) ^ 2 + (R * Real.sin α) ^ 2 := by ring
      _ = R ^ 2 := hcirc
  · have hpos : 0 < R * Real.cos α := mul_pos hR hcos
    linarith
  · intro x hx
    have hsq : (x - R * Real.cos α) * (x + R * Real.cos α) = 0 := by linarith
    rcases mul_eq_zero.mp hsq with h | h
    · right; linarith
    · left; linarith
  · ring

/-- For `c > 0`, a spacetime interval is null (`c² dt² - dx² = 0`) if and only if
`|dx| = c |dt|`. -/
theorem minkowski_null_iff {c dt dx : ℝ} (hc : 0 < c) :
    c ^ 2 * dt ^ 2 - dx ^ 2 = 0 ↔ |dx| = c * |dt| := by
  rw [sub_eq_zero, eq_comm, show c ^ 2 * dt ^ 2 = (c * dt) ^ 2 by ring,
    sq_eq_sq_iff_abs_eq_abs, abs_mul, abs_of_pos hc]

/-- For `c > 0`, a spacetime interval is strictly timelike (`c² dt² - dx² > 0`)
if and only if `|dx| < c |dt|`. -/
theorem minkowski_timelike_iff {c dt dx : ℝ} (hc : 0 < c) :
    0 < c ^ 2 * dt ^ 2 - dx ^ 2 ↔ |dx| < c * |dt| := by
  rw [sub_pos, show c ^ 2 * dt ^ 2 = (c * dt) ^ 2 by ring,
    sq_lt_sq, abs_mul, abs_of_pos hc]

/-- Positive-frequency dispersion branch `ω(k) = u₀ √(k² + k_w²)`. -/
noncomputable def dispersionOmega (u0 kw k : ℝ) : ℝ :=
  u0 * Real.sqrt (k ^ 2 + kw ^ 2)

/-- The dispersion branch satisfies `ω(k)² = u₀² (k² + k_w²)`. -/
theorem dispersionOmega_sq (u0 kw k : ℝ) :
    dispersionOmega u0 kw k ^ 2 = u0 ^ 2 * (k ^ 2 + kw ^ 2) := by
  unfold dispersionOmega
  rw [mul_pow, Real.sq_sqrt (by positivity)]

/-- Explicit derivative `dω / dk = u₀ k / √(k² + k_w²)` for `k > 0`. -/
theorem hasDerivAt_dispersionOmega {u0 kw k : ℝ} (hk : 0 < k) :
    HasDerivAt (dispersionOmega u0 kw) (u0 * k / Real.sqrt (k ^ 2 + kw ^ 2)) k := by
  unfold dispersionOmega
  have hinner : HasDerivAt (fun x : ℝ => x ^ 2 + kw ^ 2) (2 * k) k := by
    simpa using HasDerivAt.fun_add (hasDerivAt_pow 2 k) (hasDerivAt_const k (kw ^ 2))
  have hsqrt : HasDerivAt (fun x : ℝ => Real.sqrt (x ^ 2 + kw ^ 2))
      ((2 * k) / (2 * Real.sqrt (k ^ 2 + kw ^ 2))) k :=
    HasDerivAt.sqrt hinner (by positivity)
  have hmul : HasDerivAt (fun x : ℝ => u0 * Real.sqrt (x ^ 2 + kw ^ 2))
      (u0 * ((2 * k) / (2 * Real.sqrt (k ^ 2 + kw ^ 2)))) k :=
    HasDerivAt.const_mul u0 hsqrt
  have hsqrt_ne : Real.sqrt (k ^ 2 + kw ^ 2) ≠ 0 :=
    (Real.sqrt_pos.mpr (by positivity)).ne'
  have hval : u0 * k / Real.sqrt (k ^ 2 + kw ^ 2) =
      u0 * ((2 * k) / (2 * Real.sqrt (k ^ 2 + kw ^ 2))) := by
    field_simp [hsqrt_ne]
  rw [hval]
  exact hmul

/-- For any differentiable `ω` satisfying `ω(x)² = u₀² (x² + k_w²)` with `k > 0`
and `u₀ > 0`, the phase and group velocities obey `(ω(k) / k) * ω'(k) = u₀²`. -/
theorem phase_group_velocity_product_of_hasDerivAt {ω : ℝ → ℝ} {u0 kw k ω' : ℝ}
    (hk : 0 < k) (_hu0 : 0 < u0)
    (hrel : ∀ x : ℝ, ω x ^ 2 = u0 ^ 2 * (x ^ 2 + kw ^ 2))
    (hderiv : HasDerivAt ω ω' k) :
    (ω k / k) * ω' = u0 ^ 2 := by
  have h1 : HasDerivAt (fun x => ω x ^ 2) (2 * ω k * ω') k := by
    have hp : HasDerivAt (fun x => ω x ^ 2) (((2 : ℕ) : ℝ) * ω k ^ (2 - 1) * ω') k :=
      hderiv.pow 2
    simpa [mul_assoc] using hp
  have h2 : HasDerivAt (fun x => u0 ^ 2 * (x ^ 2 + kw ^ 2)) (u0 ^ 2 * (2 * k)) k := by
    have hpoly : HasDerivAt (fun x : ℝ => x ^ 2 + kw ^ 2) (2 * k) k := by
      simpa using HasDerivAt.fun_add (hasDerivAt_pow 2 k) (hasDerivAt_const k (kw ^ 2))
    exact HasDerivAt.const_mul (u0 ^ 2) hpoly
  have hfun : (fun x => ω x ^ 2) = (fun x => u0 ^ 2 * (x ^ 2 + kw ^ 2)) :=
    funext hrel
  rw [hfun] at h1
  have heq : 2 * ω k * ω' = u0 ^ 2 * (2 * k) := h1.unique h2
  have hk_ne : k ≠ 0 := hk.ne'
  field_simp [hk_ne]
  linarith

/-- For the positive-frequency dispersion branch `ω(k) = u₀ √(k² + k_w²)` with
`k > 0` and `u₀ > 0`, the product of phase and group velocity equals `u₀²`. -/
theorem phase_group_velocity_product {u0 kw k : ℝ} (hk : 0 < k) (hu0 : 0 < u0) :
    (dispersionOmega u0 kw k / k) * deriv (dispersionOmega u0 kw) k = u0 ^ 2 := by
  rw [(hasDerivAt_dispersionOmega hk).deriv]
  exact phase_group_velocity_product_of_hasDerivAt hk hu0
    (dispersionOmega_sq u0 kw) (hasDerivAt_dispersionOmega hk)

/-- Apparent 3-brane speed for a foliation tilted by angle `ψ` with bulk drift `u_w`:
`v_app(u₀, u_w, ψ) = u₀ sec ψ - u_w tan ψ`. -/
noncomputable def tiltedFoliationSpeed (u0 uw ψ : ℝ) : ℝ :=
  u0 * (1 / Real.cos ψ) - uw * (Real.sin ψ / Real.cos ψ)

/-- For `cos ψ ≠ 0`, `u₀ sec ψ - u_w tan ψ = (u₀ - u_w sin ψ) / cos ψ`. -/
theorem tilted_foliation_speed_eq {u0 uw ψ : ℝ} (hcos : Real.cos ψ ≠ 0) :
    tiltedFoliationSpeed u0 uw ψ = (u0 - uw * Real.sin ψ) / Real.cos ψ := by
  unfold tiltedFoliationSpeed
  field_simp [hcos]
  ring

/-- For `cos ψ > 0`, apparent tilted speed exceeds `u₀` if and only if
`u_w sin ψ < u₀ (1 - cos ψ)`. -/
theorem tilted_foliation_speed_gt_iff {u0 uw ψ : ℝ} (hcos : 0 < Real.cos ψ) :
    u0 < tiltedFoliationSpeed u0 uw ψ ↔ uw * Real.sin ψ < u0 * (1 - Real.cos ψ) := by
  rw [tilted_foliation_speed_eq hcos.ne', lt_div_iff₀ hcos]
  constructor <;> intro h <;> linarith

end FoliationVerification.Kinematics
