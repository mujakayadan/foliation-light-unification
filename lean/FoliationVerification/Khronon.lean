import Mathlib.Tactic
import Mathlib.Topology.Algebra.GroupWithZero

/-!
# Khronon Scalar Sound-Speed Stability (`Khronon.lean`)

Formalizes the khronon scalar squared sound speed in non-projectable
Hořava–Lifshitz gravity:
`c_s²(α, λ) = ((2 - α) / α) * ((λ - 1) / (3λ - 1))`,
proving the exact positivity domain `c_s² > 0 ↔ (λ > 1 ∨ λ < 1/3)` for
`0 < α < 2`, and the directional IR limit along `α = κ (λ - 1)` (`κ > 0`) as
`λ → 1⁺` equaling `1 / κ`.
-/

namespace FoliationVerification.Khronon

open Filter Topology

/-- Khronon scalar squared sound speed `c_s²(α, λ) = ((2 - α) / α) * ((λ - 1) / (3λ - 1))`. -/
noncomputable def khrononCsSq (α lam : ℝ) : ℝ :=
  ((2 - α) / α) * ((lam - 1) / (3 * lam - 1))

/-- For `0 < α < 2`, the khronon scalar mode avoids gradient instability
(`c_s² > 0`) if and only if `λ > 1` or `λ < 1/3`. -/
theorem cs_sq_pos_iff {α lam : ℝ} (hα0 : 0 < α) (hα2 : α < 2) :
    0 < khrononCsSq α lam ↔ 1 < lam ∨ lam < 1 / 3 := by
  unfold khrononCsSq
  have hpref : 0 < (2 - α) / α := div_pos (by linarith) hα0
  constructor
  · intro h
    rcases le_or_gt ((lam - 1) / (3 * lam - 1)) 0 with hq | hq
    · exfalso
      nlinarith
    · rw [div_pos_iff] at hq
      rcases hq with ⟨h1, _⟩ | ⟨_, h2⟩
      · left; linarith
      · right; linarith
  · intro h
    refine mul_pos hpref ?_
    rcases h with hgt | hlt
    · exact div_pos (by linarith) (by linarith)
    · exact div_pos_of_neg_of_neg (by linarith) (by linarith)

/-- Along the IR trajectory `α = κ (λ - 1)` with `κ > 0`, the khronon squared
sound speed converges to `1 / κ` as `λ → 1⁺`. -/
theorem cs_sq_tendsto_inv_kappa {κ : ℝ} (hκ : 0 < κ) :
    Tendsto (fun lam : ℝ => khrononCsSq (κ * (lam - 1)) lam) (𝓝[>] 1) (𝓝 (1 / κ)) := by
  let g : ℝ → ℝ := fun lam => (2 - κ * (lam - 1)) / (κ * (3 * lam - 1))
  have heq : (fun lam : ℝ => khrononCsSq (κ * (lam - 1)) lam) =ᶠ[𝓝[>] 1] g := by
    refine Filter.eventuallyEq_of_mem self_mem_nhdsWithin fun lam hlam => ?_
    have h1 : (1 : ℝ) < lam := Set.mem_Ioi.mp hlam
    have hlam1 : lam - 1 ≠ 0 := by linarith
    have hκ_ne : κ ≠ 0 := hκ.ne'
    dsimp [khrononCsSq, g]
    field_simp [hκ_ne, hlam1]
  have hnum : Tendsto (fun lam : ℝ => 2 - κ * (lam - 1)) (𝓝 1) (𝓝 (2 - κ * (1 - 1))) :=
    tendsto_const_nhds.sub (tendsto_const_nhds.mul (tendsto_id.sub tendsto_const_nhds))
  have hden : Tendsto (fun lam : ℝ => κ * (3 * lam - 1)) (𝓝 1) (𝓝 (κ * (3 * 1 - 1))) :=
    tendsto_const_nhds.mul ((tendsto_const_nhds.mul tendsto_id).sub tendsto_const_nhds)
  have hden_ne : κ * (3 * (1 : ℝ) - 1) ≠ 0 := by
    have : κ * (3 * (1 : ℝ) - 1) = 2 * κ := by ring
    rw [this]
    exact mul_ne_zero (by norm_num) hκ.ne'
  have hdiv : Tendsto g (𝓝 1) (𝓝 ((2 - κ * (1 - 1)) / (κ * (3 * 1 - 1)))) :=
    hnum.div hden hden_ne
  have hval : (2 - κ * (1 - 1)) / (κ * (3 * 1 - 1)) = 1 / κ := by
    have hκ_ne : κ ≠ 0 := hκ.ne'
    field_simp [hκ_ne]
    ring
  rw [hval] at hdiv
  exact (hdiv.mono_left nhdsWithin_le_nhds).congr' heq.symm

end FoliationVerification.Khronon
