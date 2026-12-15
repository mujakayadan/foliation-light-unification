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

/-- General non-projectable khronon squared sound speed for arbitrary tensor
coupling `β < 1` (arXiv:1711.08845 Eq. 4):
`c_s²(α, β, λ) = ((2 - α) / (α (1 - β))) * ((λ - 1) / (3λ - 1))`. -/
noncomputable def khrononCsSqGeneral (α β lam : ℝ) : ℝ :=
  ((2 - α) / (α * (1 - β))) * ((lam - 1) / (3 * lam - 1))

/-- At `β = 0`, `khrononCsSqGeneral` reduces to `khrononCsSq`. -/
theorem cs_sq_general_eq_beta_zero (α lam : ℝ) :
    khrononCsSqGeneral α 0 lam = khrononCsSq α lam := by
  unfold khrononCsSqGeneral khrononCsSq
  simp only [sub_zero, mul_one]

/-- For `0 < α < 2` and `β < 1`, the general non-projectable khronon scalar mode
avoids gradient instability (`c_s² > 0`) if and only if `λ > 1` or `λ < 1/3`. -/
theorem cs_sq_general_pos_iff {α β lam : ℝ} (hα0 : 0 < α) (hα2 : α < 2) (hβ1 : β < 1) :
    0 < khrononCsSqGeneral α β lam ↔ 1 < lam ∨ lam < 1 / 3 := by
  unfold khrononCsSqGeneral
  have hden : 0 < α * (1 - β) := mul_pos hα0 (by linarith)
  have hpref : 0 < (2 - α) / (α * (1 - β)) := div_pos (by linarith) hden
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

/-- Exact Cherenkov-free boundary (`c_s² ≥ 1`) at `β = 0` for `0 < α < 2` and `λ > 1`:
`c_s²(α, λ) ≥ 1 ↔ α ≤ (λ - 1) / (2λ - 1)`. -/
theorem cs_sq_ge_one_iff_beta_zero {α lam : ℝ} (hα0 : 0 < α) (_hα2 : α < 2) (hlam : 1 < lam) :
    1 ≤ khrononCsSq α lam ↔ α ≤ (lam - 1) / (2 * lam - 1) := by
  unfold khrononCsSq
  have h3 : 0 < 3 * lam - 1 := by linarith
  have h2 : 0 < 2 * lam - 1 := by linarith
  have hden : 0 < α * (3 * lam - 1) := mul_pos hα0 h3
  have hprod : ((2 - α) / α) * ((lam - 1) / (3 * lam - 1)) =
      ((2 - α) * (lam - 1)) / (α * (3 * lam - 1)) := by
    rw [div_mul_div_comm]
  rw [hprod, le_div_iff₀ hden, le_div_iff₀ h2]
  constructor <;> intro h <;> nlinarith

/-- Preferred-frame PPN parameter `α₁ = -4 (α - 2β) / (1 - β)` (arXiv:1711.08845 Eq. 9). -/
noncomputable def khrononPPNAlpha1 (α β : ℝ) : ℝ :=
  -4 * (α - 2 * β) / (1 - β)

/-- Preferred-frame PPN parameter `α₂` in khronon gravity (arXiv:1711.08845 Eq. 10). -/
noncomputable def khrononPPNAlpha2 (α β lam : ℝ) : ℝ :=
  ((α - 2 * β) / (2 - α)) *
    (1 - ((α - 2 * β) * (1 + 2 * (lam - 1))) / ((1 - β) * (lam - 1)))

/-- Along the locus `α = 2β`, both preferred-frame PPN parameters vanish identically. -/
theorem ppn_vanish_of_alpha_eq_two_beta {α β lam : ℝ} (h : α = 2 * β) :
    khrononPPNAlpha1 α β = 0 ∧ khrononPPNAlpha2 α β lam = 0 := by
  unfold khrononPPNAlpha1 khrononPPNAlpha2
  rw [h]
  constructor <;> simp [sub_self]

end FoliationVerification.Khronon
