import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# Cross-Section Ordering & Traversal Reversal (Proposition 4, `CrossSection.lean`)

Formalizes the kinematic sequence reversal symmetry under `λ ↦ -λ`:
any even cross-section functional (including the sphere-through-plane area
`A(λ) = π (R² - λ²)` for `|λ| < R`) produces a palindromic sample sequence
on any reflection-symmetric sampling grid, while inverting parameter order.
-/

namespace FoliationVerification.CrossSection

/-- Sphere-through-plane cross-section area at foliation coordinate `lam`. -/
noncomputable def sphereArea (R lam : ℝ) : ℝ :=
  if |lam| < R then Real.pi * (R ^ 2 - lam ^ 2) else 0

/-- The sphere cross-section area is an even function of the foliation parameter `lam`. -/
theorem sphereArea_even (R lam : ℝ) : sphereArea R (-lam) = sphereArea R lam := by
  simp [sphereArea, abs_neg, neg_sq]

/-- Reversing the foliation parameter `λ ↦ -λ` reverses strict parameter ordering. -/
theorem reversal_orders_opposite {lam₁ lam₂ : ℝ} (h : lam₁ < lam₂) : -lam₂ < -lam₁ :=
  neg_lt_neg h

/-- Any even functional `A` sampled over a reflection-symmetric list `samples`
(`samples.reverse = samples.map (-·)`) yields a palindromic sequence of cross-sections
that is also invariant under parameter sign reversal. -/
theorem even_area_palindrome {A : ℝ → ℝ} (hEven : ∀ x, A (-x) = A x)
    {samples : List ℝ} (hSym : samples.reverse = samples.map Neg.neg) :
    (samples.map A).reverse = samples.map A ∧
    samples.map (fun lam => A (-lam)) = samples.map A := by
  refine ⟨?_, ?_⟩
  · calc
      (samples.map A).reverse = samples.reverse.map A := by rw [← List.map_reverse]
      _ = (samples.map Neg.neg).map A := by rw [hSym]
      _ = samples.map (fun x => A (-x)) := by rw [List.map_map]; rfl
      _ = samples.map A := by simp [hEven]
  · simp [hEven]

/-- Sphere-through-plane cross-sections form an exact palindrome on any
reflection-symmetric foliation grid `samples`. -/
theorem sphereArea_palindrome (R : ℝ) {samples : List ℝ}
    (hSym : samples.reverse = samples.map Neg.neg) :
    (samples.map (sphereArea R)).reverse = samples.map (sphereArea R) ∧
    samples.map (fun lam => sphereArea R (-lam)) = samples.map (sphereArea R) :=
  even_area_palindrome (sphereArea_even R) hSym

end FoliationVerification.CrossSection
